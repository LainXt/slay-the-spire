package sts1agent.combat;

import com.evacipated.cardcrawl.modthespire.Loader;
import com.evacipated.cardcrawl.modthespire.lib.SpirePatch;
import com.evacipated.cardcrawl.modthespire.lib.SpirePostfixPatch;
import com.megacrit.cardcrawl.cards.AbstractCard;
import com.megacrit.cardcrawl.cards.CardGroup;
import com.megacrit.cardcrawl.dungeons.AbstractDungeon;
import com.megacrit.cardcrawl.random.Random;
import com.megacrit.cardcrawl.relics.AbstractRelic;
import com.megacrit.cardcrawl.rooms.AbstractRoom;
import java.lang.reflect.Method;
import java.util.*;

public final class EventPrediction {
    static Random fork(Random source) {
        Random result = new Random(0L);
        result.random.setState(source.random.getState(0), source.random.getState(1));
        result.counter = source.counter;
        return result;
    }

    private static Map<String, Object> describe(AbstractCard card) {
        Map<String, Object> result = new HashMap<>();
        result.put("id", card.cardID);
        result.put("type", card.type.name());
        result.put("cost", card.cost);
        return result;
    }

    private static void library(Map<String, Object> result) {
        AbstractRoom room = AbstractDungeon.getCurrRoom();
        int rare = room.baseRareCardChance;
        int uncommon = room.baseUncommonCardChance;
        for (AbstractRelic relic : AbstractDungeon.player.relics) {
            if (!relic.getClass().getName().startsWith("com.megacrit.cardcrawl.relics.")) return;
            rare = relic.changeRareCardRewardChance(rare);
            uncommon = relic.changeUncommonCardRewardChance(uncommon);
        }
        Random rng = fork(AbstractDungeon.cardRng);
        List<Map<String, Object>> cards = new ArrayList<>();
        Set<String> seen = new HashSet<>();
        for (int i = 0; i < 4096 && cards.size() < 20; i++) {
            int roll = rng.random(99) + AbstractDungeon.cardBlizzRandomizer;
            CardGroup pool = roll < rare ? AbstractDungeon.rareCardPool :
                roll < rare + uncommon ? AbstractDungeon.uncommonCardPool : AbstractDungeon.commonCardPool;
            if (pool.isEmpty()) return;
            AbstractCard card = pool.getRandomCard(rng);
            if (seen.add(card.cardID)) cards.add(0, describe(card));
        }
        if (cards.size() == 20) result.put("library_cards", cards);
    }

    private static void livingWall(Map<String, Object> result) {
        if (!Loader.isModLoaded("RandomNumberPredictionMaster")) return;
        try {
            Class<?> predictor = Class.forName("randomNumberPredictionMaster.predictors.transformPredictors.TransCardPredictor");
            Method transform = predictor.getMethod("transformCard", AbstractCard.class, Random.class);
            Map<String, Object> outcomes = new HashMap<>();
            for (AbstractCard card : CardGroup.getGroupWithoutBottledCards(AbstractDungeon.player.masterDeck.getPurgeableCards()).group) {
                if (!card.cardID.startsWith("Strike_") && !card.cardID.startsWith("Defend_")) continue;
                if (!outcomes.containsKey(card.cardID)) {
                    AbstractCard next = (AbstractCard) transform.invoke(null, card, fork(AbstractDungeon.miscRng));
                    outcomes.put(card.cardID, describe(next));
                }
            }
            if (!outcomes.isEmpty()) result.put("transform_cards", outcomes);
        } catch (ReflectiveOperationException | LinkageError ignored) {
            // Unsupported Workshop version. Keep the ordinary event choices usable.
        }
    }

    @SpirePatch(cls="communicationmod.GameStateConverter", method="getEventState", optional=true)
    public static class Event {
        @SpirePostfixPatch
        public static HashMap<String, Object> postfix(HashMap<String, Object> __result) {
            List<?> options = (List<?>) __result.get("options");
            if (options != null && options.size() > 1) {
                if ("The Library".equals(__result.get("event_id"))) library(__result);
                if ("Living Wall".equals(__result.get("event_id"))) livingWall(__result);
            }
            return __result;
        }
    }

    @SpirePatch(cls="communicationmod.GameStateConverter", method="getGridState", optional=true)
    public static class Grid {
        @SpirePostfixPatch
        public static HashMap<String, Object> postfix(HashMap<String, Object> __result) {
            if (Boolean.TRUE.equals(__result.get("for_transform")) &&
                AbstractDungeon.getCurrRoom().event instanceof com.megacrit.cardcrawl.events.exordium.LivingWall)
                livingWall(__result);
            return __result;
        }
    }
}
