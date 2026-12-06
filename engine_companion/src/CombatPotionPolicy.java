package sts1agent.combat;

import com.evacipated.cardcrawl.modthespire.lib.SpirePatch;
import com.evacipated.cardcrawl.modthespire.lib.SpirePostfixPatch;
import com.megacrit.cardcrawl.characters.AbstractPlayer;
import com.megacrit.cardcrawl.dungeons.AbstractDungeon;
import com.megacrit.cardcrawl.monsters.AbstractMonster;
import com.megacrit.cardcrawl.potions.AbstractPotion;
import com.megacrit.cardcrawl.potions.PotionSlot;
import com.megacrit.cardcrawl.rooms.AbstractRoom;
import com.megacrit.cardcrawl.rooms.MonsterRoomBoss;
import sts1solver.search.Limits;
import sts1solver.search.PotionBook;
import sts1solver.search.PotionPolicy;

/** Keep the real fight's reserve price fixed while the solver visits cloned inventories. */
public final class CombatPotionPolicy {
    enum Reserve { DEFAULT, FULL_BELT, DANGER, HEART, FORCED }
    private static volatile Reserve reserve = Reserve.DEFAULT;

    static void begin(AbstractPlayer player, AbstractRoom room) {
        boolean usable = false;
        boolean forced = false;
        int occupied = 0;
        for (int i = 0; i < player.potions.size(); i++) {
            AbstractPotion potion = player.potions.get(i);
            if (potion == null || potion instanceof PotionSlot) continue;
            occupied++;
            PotionPolicy.Mode mode = PotionPolicy.modeFor(i, potion.ID);
            if (mode != PotionPolicy.Mode.DISABLED && PotionBook.usable(potion)) {
                usable = true;
                forced |= mode == PotionPolicy.Mode.FORCE;
            }
        }
        boolean heart = false;
        if (AbstractDungeon.actNum == 4 && room.monsters != null) {
            for (AbstractMonster monster : room.monsters.monsters) {
                if ("CorruptHeart".equals(monster.id)) heart = true;
            }
        }
        reserve = classify(usable && Limits.potionsOffered(), heart, room instanceof MonsterRoomBoss,
                player.currentHealth, player.maxHealth, occupied >= player.potionSlots, forced);
        sts1solver.util.Log.info("Companion potion reserve: " + reserve + " on floor " + AbstractDungeon.floorNum);
    }

    static Reserve classify(boolean usable, boolean heart, boolean boss, int hp, int maxHp,
                            boolean full, boolean forced) {
        if (!usable) return Reserve.DEFAULT;
        if (heart) return Reserve.HEART;
        if (boss || hp * 2 <= maxHp) return Reserve.DANGER;
        if (full) return Reserve.FULL_BELT;
        return forced ? Reserve.FORCED : Reserve.DEFAULT;
    }

    static void clear() {
        reserve = Reserve.DEFAULT;
    }

    @SpirePatch(clz = Limits.class, method = "potionTiers")
    public static class Tiers {
        @SpirePostfixPatch
        public static boolean postfix(boolean __result) {
            // Upstream's single-tier mode permits every legal potion from the first branch.
            return __result && reserve == Reserve.DEFAULT;
        }
    }

    @SpirePatch(clz = PotionBook.class, method = "valueForId")
    public static class Price {
        @SpirePostfixPatch
        public static int postfix(int __result) {
            switch (reserve) {
                case HEART: return 0;
                case DANGER: return (__result + 2) / 3;
                case FULL_BELT: return (__result + 1) / 2;
                default: return __result;
            }
        }
    }

    @SpirePatch(clz = PotionPolicy.class, method = "cacheTag")
    public static class Cache {
        @SpirePostfixPatch
        public static String postfix(String __result) {
            return reserve == Reserve.DEFAULT ? __result : __result + "|agent-reserve-v1:" + reserve;
        }
    }
}
