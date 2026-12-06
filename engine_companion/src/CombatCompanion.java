package sts1agent.combat;

import basemod.BaseMod;
import basemod.interfaces.PostInitializeSubscriber;
import basemod.interfaces.PostUpdateSubscriber;
import com.evacipated.cardcrawl.modthespire.lib.SpireInitializer;
import com.megacrit.cardcrawl.actions.utility.ChooseOneColorless;
import com.megacrit.cardcrawl.cards.AbstractCard;
import com.megacrit.cardcrawl.characters.AbstractPlayer;
import com.megacrit.cardcrawl.core.CardCrawlGame;
import com.megacrit.cardcrawl.dungeons.AbstractDungeon;
import com.megacrit.cardcrawl.rooms.AbstractRoom;
import com.sun.net.httpserver.Headers;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;
import sts1solver.Gameplay;
import sts1solver.drive.Driver;
import sts1solver.mirror.World;
import sts1solver.search.Limits;
import sts1solver.search.Solver;

import java.io.IOException;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.regex.Pattern;

@SpireInitializer
public final class CombatCompanion implements PostInitializeSubscriber, PostUpdateSubscriber {
    private static final String HOST = "127.0.0.1";
    private static final int DEFAULT_PORT = 8767;
    private static final long LEASE_NANOS = TimeUnit.SECONDS.toNanos(8);
    private static final long QUEUE_NANOS = TimeUnit.SECONDS.toNanos(8);
    private static final long SETTLE_NANOS = TimeUnit.SECONDS.toNanos(8);
    private static final long RETIRE_NANOS = TimeUnit.SECONDS.toNanos(30);
    private static final int MAX_RETIRED = 256;
    private static final Pattern TOKEN = Pattern.compile("[a-fA-F0-9]{32}");
    private static final Pattern FLOOR = Pattern.compile("[0-9]{1,9}");

    private final Object lock = new Object();
    private final Map<String, Long> retired = new LinkedHashMap<>();
    private final int port = Integer.getInteger("sts1.agent.port", DEFAULT_PORT);
    private Session active;
    private static volatile boolean leased;
    private volatile Boolean potionsOffered;
    private boolean potionStatusUnavailable;

    public static void initialize() {
        BaseMod.subscribe(new CombatCompanion());
    }

    public static boolean ownsCombat() {
        if (leased) {
            return true;
        }
        AbstractRoom room = currentRoom();
        return room != null && room.phase == AbstractRoom.RoomPhase.COMBAT
                && (solverOccupied() || Gameplay.pendingForTest() || Gameplay.stepTarget() >= 0);
    }

    @Override
    public void receivePostInitialize() {
        daemon("STS1 Agent combat listener", this::startServer).start();
    }

    private static Thread daemon(String label, Runnable task) {
        Thread thread = new Thread(task, label);
        thread.setDaemon(true);
        return thread;
    }

    private void startServer() {
        try {
            if (port < 1 || port > 65535) {
                throw new IllegalArgumentException("sts1.agent.port must be between 1 and 65535");
            }
            HttpServer server = HttpServer.create(new InetSocketAddress(HOST, port), 8);
            ExecutorService executor = Executors.newFixedThreadPool(2, task -> daemon("STS1 Agent combat HTTP", task));
            try {
                server.setExecutor(executor);
                server.createContext("/", this::handle);
                server.start();
            } catch (RuntimeException error) {
                server.stop(0);
                executor.shutdownNow();
                throw error;
            }
        } catch (IOException | RuntimeException | LinkageError error) {
            System.err.println("[STS1 Agent Combat] Could not start companion: " + error);
        }
    }

    private void handle(HttpExchange exchange) throws IOException {
        try {
            Headers headers = exchange.getRequestHeaders();
            boolean trustedOrigin = (HOST + ":" + port).equals(single(headers, "Host"))
                    && !headers.containsKey("Origin");
            if (!trustedOrigin) {
                respond(exchange, new Reply(403, "idle", "Loopback request required."));
                return;
            }
            String path = exchange.getRequestURI().getRawPath();
            if ("/health".equals(path) && "GET".equals(exchange.getRequestMethod())) {
                respond(exchange, new Reply(200, "idle", null, potionsOffered));
                return;
            }
            if (!"/start".equals(path) && !"/status".equals(path) && !"/stop".equals(path)) {
                respond(exchange, new Reply(404, "idle", "Unknown endpoint."));
                return;
            }
            if (!"POST".equals(exchange.getRequestMethod())) {
                exchange.getResponseHeaders().set("Allow", "POST");
                respond(exchange, new Reply(405, "idle", "POST required."));
                return;
            }
            String token = single(headers, "X-STS1-Session");
            if (token == null || !TOKEN.matcher(token).matches()) {
                respond(exchange, new Reply(403, "idle", "Valid session token required."));
                return;
            }
            int floor = -1;
            if ("/start".equals(path)) {
                String requestedFloor = single(headers, "X-STS1-Floor");
                if (requestedFloor == null || !FLOOR.matcher(requestedFloor).matches()) {
                    respond(exchange, new Reply(400, "idle", "Valid floor number required."));
                    return;
                }
                floor = Integer.parseInt(requestedFloor);
            }
            respond(exchange, request(path, token, floor, System.nanoTime()));
        } finally {
            exchange.close();
        }
    }

    private static String single(Headers headers, String name) {
        List<String> values = headers.get(name);
        return values == null || values.size() != 1 ? null : values.get(0);
    }

    private Reply request(String path, String token, int floor, long now) {
        synchronized (lock) {
            retired.values().removeIf(deadline -> now - deadline >= 0);
            if (active != null && active.token.equals(token)) {
                if ("/start".equals(path) && floor != active.floor) {
                    return new Reply(400, "idle", "Session token already belongs to another floor.");
                }
                if ("/stop".equals(path) && !active.terminal()) {
                    active.stopRequested = true;
                } else if ("/status".equals(path) && !active.terminal() && now - active.deadline < 0) {
                    active.deadline = now + LEASE_NANOS;
                }
                return new Reply(200, active.status, active.stopRequested && !active.terminal()
                        ? "Stop queued." : active.message, active.terminal() ? null : potionsOffered);
            }
            if ("/stop".equals(path)) {
                // Cancellation may win the race with a timed-out or reordered start request.
                retire(token, now);
                return new Reply(200, "idle", null);
            }
            if (active != null && !active.terminal()) {
                return new Reply(200, "busy", "Another session owns the solver.");
            }
            if ("/start".equals(path)) {
                if (retired.containsKey(token)) {
                    return new Reply(200, "stalled", "This session has already ended or was cancelled.");
                }
                if (active != null) {
                    retire(active.token, now);
                }
                active = new Session(token, floor, now);
                leased = true;
                return new Reply(200, active.status, null, potionsOffered);
            }
            return new Reply(200, "idle", null);
        }
    }

    private void retire(String token, long now) {
        retired.put(token, now + RETIRE_NANOS);
        if (retired.size() > MAX_RETIRED) {
            retired.remove(retired.keySet().iterator().next());
        }
    }

    @Override
    public void receivePostUpdate() {
        if (World.anyInstalled()) {
            return;
        }
        Session session;
        synchronized (lock) {
            session = active;
            if (session != null && session.terminal()) {
                session = null;
            }
        }
        try {
            updatePotionStatus();
            if (session != null) {
                tick(session, System.nanoTime());
            }
        } catch (RuntimeException | LinkageError error) {
            if (session != null) {
                abort(session, "Solver failed on the game thread.");
            }
            System.err.println("[STS1 Agent Combat] Game thread update failed: " + error);
        }
    }

    private void updatePotionStatus() {
        if (!potionStatusUnavailable) {
            try {
                potionsOffered = Limits.potionsOffered();
            } catch (RuntimeException | LinkageError error) {
                potionStatusUnavailable = true;
                System.err.println("[STS1 Agent Combat] Potion setting unavailable: " + error);
            }
        }
    }

    private void tick(Session session, long now) {
        AbstractRoom room = currentRoom();
        if (session.started && (session.room.isBattleOver || (session.room == room
                && session.player == AbstractDungeon.player && combatFinished(room)))) {
            // Clear our upstream flags before permitting the next independent session.
            stopOwnedSolver(session);
            update(session, "complete", null);
            return;
        }
        if (session.stopRequested || now - session.deadline >= 0) {
            abort(session, session.stopRequested ? "Stopped." : "Session lease expired.");
            return;
        }
        if (AbstractDungeon.floorNum != session.floor || room == null || room.isBattleOver
                || room.phase != AbstractRoom.RoomPhase.COMBAT || AbstractDungeon.player == null) {
            abort(session, "The requested room is no longer in combat.");
            return;
        }
        if (session.room == null) {
            session.room = room;
            session.player = AbstractDungeon.player;
        } else if (session.room != room || session.player != AbstractDungeon.player) {
            abort(session, "The original combat changed.");
            return;
        }
        if (!session.started) {
            if (solverOccupied() || Gameplay.stepTarget() >= 0) {
                update(session, "busy", "The in-game solver is already in use.");
                return;
            }
            if (Gameplay.currentPlan() != null) {
                // Clear an idle finished or paused plan left over from an earlier solve.
                Gameplay.reset();
            }
            if (now - session.queuedAt >= QUEUE_NANOS) {
                abort(session, "The current battle did not settle in time.");
                return;
            }
            if (AbstractDungeon.isFadingIn || AbstractDungeon.isFadingOut || Gameplay.pauseMenuUp()) {
                return;
            }
            if (session.stopRequested || System.nanoTime() - session.deadline >= 0) {
                abort(session, "Session cancelled before combat handoff.");
                return;
            }
            if (!session.toolboxAnswered && AbstractDungeon.player.hasRelic("Toolbox")
                    && AbstractDungeon.actionManager != null
                    && AbstractDungeon.actionManager.currentAction instanceof ChooseOneColorless
                    && Driver.isCombatCardReward()) {
                List<AbstractCard> picks = Driver.heuristicPicks();
                if (picks == null || picks.size() != 1 || !Driver.answerCardReward(picks.get(0))) {
                    abort(session, "The solver could not answer the Toolbox selection.");
                    return;
                }
                session.toolboxAnswered = true;
                sts1solver.util.Log.info("Companion Toolbox pick: " + picks.get(0).cardID
                        + " on floor " + session.floor);
                return; // The game puts the chosen card into the hand on subsequent updates.
            }
            if (!Gameplay.inCombatForTest() || !Gameplay.engineSettledForTest()) {
                return;
            }
            session.started = true;
            session.solverWorld = Gameplay.worldSwitchCount();
            CombatPotionPolicy.begin(session.player, room);
            Gameplay.startQuickSolve(true);
            update(session, "running", null);
            return;
        }
        if (!Gameplay.autoplayArmed() && !Gameplay.autopilot()) {
            Solver.Result plan = Gameplay.currentPlan();
            // A timed slice can stop at the zero-potion tier. Resume only our own
            // unplayed, timed-out search, while all room and lease checks still hold.
            if (plan != null && !plan.win && !plan.escaped && plan.pausedSnapshot
                    && "time".equals(plan.reason) && Gameplay.currentStep() == 0
                    && session.searchArmed && !solverOccupied() && !Gameplay.pauseMenuUp()
                    && session.solverWorld == Gameplay.worldSwitchCount() && session.resumes < 2) {
                session.resumes++;
                if (Limits.potionsOffered() && Gameplay.canSkipTier()) {
                    Gameplay.skipTier();
                }
                Gameplay.startQuickSolve(true);
                return;
            }
            // The solver disarms as it dispatches the last card. Damage and room rewards
            // can take several more game updates. Retain the lease until the room settles.
            if (session.settleDeadline == 0 && !Gameplay.hasPlan() && plan != null && (plan.win || plan.escaped)) {
                session.settleDeadline = now + SETTLE_NANOS;
            }
            if (session.settleDeadline != 0 && now - session.settleDeadline < 0) {
                return;
            }
            if (!solverOccupied() && Gameplay.stepTarget() < 0 && Gameplay.currentPlan() != null) {
                Gameplay.reset();
            }
            update(session, "stalled", "The in-game solver stopped before the battle finished.");
        }
        session.searchArmed = Gameplay.autoplayArmed();
    }

    private static AbstractRoom currentRoom() {
        if (CardCrawlGame.mode != CardCrawlGame.GameMode.GAMEPLAY || AbstractDungeon.currMapNode == null) {
            return null;
        }
        return AbstractDungeon.getCurrRoom();
    }

    private static boolean combatFinished(AbstractRoom room) {
        return room != null && (room.isBattleOver || room.phase != AbstractRoom.RoomPhase.COMBAT
                || AbstractDungeon.screen == AbstractDungeon.CurrentScreen.DEATH);
    }

    private static boolean solverOccupied() {
        return Gameplay.quickSearching() || Gameplay.deepSearching() || Gameplay.replanSearching()
                || Gameplay.autoplayArmed() || Gameplay.autopilot() || Gameplay.solveQueuedForTest();
    }

    private void abort(Session session, String message) {
        try {
            stopOwnedSolver(session);
        } catch (RuntimeException | LinkageError error) {
            System.err.println("[STS1 Agent Combat] Could not stop solver: " + error);
            message = "The in-game solver could not be stopped automatically.";
        }
        update(session, "stalled", message);
    }

    private static void stopOwnedSolver(Session session) {
        if (!session.started || session.solverWorld != Gameplay.worldSwitchCount()
                || (!Gameplay.autopilot() && !Gameplay.autoplayArmed())) {
            return;
        }
        if (Gameplay.autopilot()) {
            Gameplay.toggleAutopilot();
        }
        if (Gameplay.quickSearching()) {
            Gameplay.stopQuickSolve();
        } else if (Gameplay.autoplayArmed() || Gameplay.solveQueuedForTest()) {
            // No running quick search exists to disarm a queued solve via stopQuickSolve().
            Gameplay.reset();
        }
    }

    private void update(Session session, String status, String message) {
        synchronized (lock) {
            session.status = status;
            session.message = message;
            leased = !session.terminal();
            if (!leased) CombatPotionPolicy.clear();
        }
    }

    private static void respond(HttpExchange exchange, Reply reply) throws IOException {
        String json = "{\"status\":\"" + reply.status + "\"";
        if (reply.message != null) {
            json += ",\"message\":\"" + reply.message + "\"";
        }
        if (reply.potions != null) {
            json += ",\"potions_offered\":" + reply.potions;
        }
        byte[] bytes = (json + "}").getBytes(StandardCharsets.UTF_8);
        exchange.getResponseHeaders().set("Content-Type", "application/json; charset=utf-8");
        exchange.getResponseHeaders().set("Cache-Control", "no-store");
        exchange.sendResponseHeaders(reply.code, bytes.length);
        try (OutputStream output = exchange.getResponseBody()) {
            output.write(bytes);
        }
    }

    private static final class Session {
        final String token;
        final int floor;
        final long queuedAt;
        volatile long deadline;
        volatile boolean stopRequested;
        String status = "queued";
        String message;

        // Only the game thread can read or update these references.
        AbstractRoom room;
        AbstractPlayer player;
        boolean started;
        boolean toolboxAnswered;
        int solverWorld;
        boolean searchArmed;
        int resumes;
        long settleDeadline;

        Session(String token, int floor, long now) {
            this.token = token;
            this.floor = floor;
            this.queuedAt = now;
            this.deadline = now + LEASE_NANOS;
        }

        boolean terminal() {
            return "complete".equals(status) || "stalled".equals(status) || "busy".equals(status);
        }
    }

    private static final class Reply {
        final int code;
        final String status;
        final String message;
        final Boolean potions;

        Reply(int code, String status, String message) {
            this(code, status, message, null);
        }

        Reply(int code, String status, String message, Boolean potions) {
            this.code = code;
            this.status = status;
            this.message = message;
            this.potions = potions;
        }
    }
}
