package sts1agent.combat;

import com.evacipated.cardcrawl.modthespire.lib.SpirePatch;
import com.evacipated.cardcrawl.modthespire.lib.SpirePrefixPatch;
import com.evacipated.cardcrawl.modthespire.lib.SpirePostfixPatch;
import com.evacipated.cardcrawl.modthespire.lib.SpireReturn;
import basemod.ReflectionHacks;
import com.megacrit.cardcrawl.dungeons.AbstractDungeon;
import com.megacrit.cardcrawl.map.MapRoomNode;
import com.megacrit.cardcrawl.rewards.RewardItem;
import com.megacrit.cardcrawl.screens.CardRewardScreen;
import com.megacrit.cardcrawl.ui.buttons.SkipCardButton;
import java.lang.reflect.Method;
import java.util.Locale;
import java.util.HashMap;
import sts1solver.mirror.World;

/** Keeps CommunicationMod off cloned worlds and fences writes on the live game thread. */
public final class CommunicationGuard {
    private CommunicationGuard() { }

    @SpirePatch(cls = "communicationmod.GameStateConverter", method = "convertMapRoomNodeToJson", optional = true)
    public static class BurningElite {
        @SpirePostfixPatch
        public static HashMap<String, Object> postfix(HashMap<String, Object> __result, MapRoomNode node) {
            __result.put("burning_elite", node.hasEmeraldKey);
            return __result;
        }
    }

    @SpirePatch(cls = "communicationmod.CommunicationMod", method = "receivePreUpdate", optional = true)
    public static class PreUpdate {
        @SpirePrefixPatch
        public static SpireReturn<Void> prefix() {
            return World.anyInstalled() ? SpireReturn.Return() : SpireReturn.Continue();
        }
    }

    @SpirePatch(cls = "communicationmod.CommunicationMod", method = "receivePostUpdate", optional = true)
    public static class PostUpdate {
        @SpirePrefixPatch
        public static SpireReturn<Void> prefix() {
            return World.anyInstalled() ? SpireReturn.Return() : SpireReturn.Continue();
        }
    }

    @SpirePatch(cls = "communicationmod.CommunicationMod", method = "receivePostDungeonUpdate", optional = true)
    public static class DungeonUpdate {
        @SpirePrefixPatch
        public static SpireReturn<Void> prefix() {
            return World.anyInstalled() ? SpireReturn.Return() : SpireReturn.Continue();
        }
    }

    @SpirePatch(cls = "communicationmod.CommandExecutor", method = "executeCommand", paramtypez = {String.class}, optional = true)
    public static class Command {
        @SpirePrefixPatch
        public static SpireReturn<Boolean> prefix(String command) {
            String verb = command.trim().toLowerCase(Locale.ROOT);
            if ("state".equals(verb)) {
                return SpireReturn.Continue();
            }
            if (!CombatCompanion.ownsCombat()) {
                if ("skip".equals(verb) || "return".equals(verb)) {
                    consumeSkippedCardReward();
                }
                return SpireReturn.Continue();
            }
            try {
                Method send = Class.forName("communicationmod.CommunicationMod").getDeclaredMethod("sendMessage", String.class);
                send.setAccessible(true);
                send.invoke(null, "{\"error\":\"The engine solver controls this fight. Stop it before sending a game action.\",\"ready_for_command\":false}");
            } catch (ReflectiveOperationException | RuntimeException error) {
                System.err.println("[STS1 Agent Combat] CommunicationMod action blocked: " + error);
            }
            return SpireReturn.Return(false);
        }
    }

    private static void consumeSkippedCardReward() {
        if (AbstractDungeon.screen != AbstractDungeon.CurrentScreen.CARD_REWARD
                || AbstractDungeon.previousScreen != AbstractDungeon.CurrentScreen.COMBAT_REWARD) {
            return;
        }
        try {
            CardRewardScreen screen = AbstractDungeon.cardRewardScreen;
            SkipCardButton button = ReflectionHacks.getPrivate(screen, CardRewardScreen.class, "skipButton");
            if (!Boolean.FALSE.equals(ReflectionHacks.getPrivate(button, SkipCardButton.class, "isHidden"))) {
                return;
            }
            RewardItem reward = ReflectionHacks.getPrivate(screen, CardRewardScreen.class, "rItem");
            if (reward != null && reward.type == RewardItem.RewardType.CARD
                    && AbstractDungeon.combatRewardScreen.rewards.contains(reward)) {
                // The normal game "Skip" only closes the picker. Autoplay wants to decline this reward.
                Method takeReward = CardRewardScreen.class.getDeclaredMethod("takeReward");
                takeReward.setAccessible(true);
                takeReward.invoke(screen);
            }
        } catch (ReflectiveOperationException | RuntimeException error) {
            // The Python fallback can still ignore the same reward after returning to the list.
            System.err.println("[STS1 Agent Combat] Could not remove skipped card reward: " + error);
        }
    }
}
