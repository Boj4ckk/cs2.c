#pragma once
/* =========================================================================
 * cs2_weapons.cuh -- Valve CS2 (2026) weapon table + exact Valve recoil tables, host + device.
 *
 * Source: /scratch/cs2sim/assets/exported/weapons/scripts/weapons.vdata
 *   weapon_knife, weapon_glock, weapon_usp_silencer, weapon_deagle,
 *   weapon_ak47, weapon_m4a1 (= M4A4 in CS2), weapon_awp, weapon_c4.
 * Every field is the vdata primary-mode value ([0] of the [unzoomed, zoomed]
 * pairs) EXCEPT these code-side values that vdata does not carry:
 *   - reload_time            : gameplay reload durations (not in vdata)
 *   - max_reserve            : CS2 gameplay reserve (vdata stores ammo-type caps)
 *   - KNIFE range/cycle      : 64 u melee reach / 0.40 s swing (vdata: 4096 / [0.15,0.3])
 *   - C4 damage              : 0 (C4 cannot shoot; vdata base value is 50)
 *
 * Recoil (replaces the old hand-drawn AK/M4 spray approximation):
 *   m_nRecoilSeed, m_flRecoilMagnitude(+Variance), m_flRecoilAngle(+Variance) are verbatim vdata
 *   values (mode 0 in CS2WeaponSpec, mode 1 "alt" in CS2_RECOIL_ALT). The per-shot table is Valve's
 *   CCSWeaponInfo::GenerateRecoilTable (cstrike15 cs_weapon_parse.cpp) driven by Valve's
 *   CUniformRandomStream (vstdlib/random.cpp): Park-Miller minimal standard with a 32-entry
 *   Bays-Durham shuffle, RandomFloat computed through the same double-precision AM scaling.
 *   Integer + IEEE double/float ops only (no transcendental), so host and device are bit-identical.
 * ========================================================================= */
#include "engine/types.h"

/* Field order matches CS2WeaponSpec (cs2_types.h V2):
 * damage, armor_ratio, headshot_mult, range, range_modifier, cycle_time, max_speed,
 * spread, inacc_stand, inacc_crouch, inacc_move, inacc_fire, inacc_jump,
 * recovery_stand, recovery_crouch,
 * recoil_mag, recoil_mag_var, recoil_angle, recoil_angle_var, reload_time,
 * recoil_seed, max_clip, max_reserve, full_auto, kill_award, penetration (vdata m_flPenetration) */
#define CS2_WEAPON_TABLE_INIT { \
  /*  0 CS2_WPN_KNIFE        */ {  50.0f, 1.7000f, 4.000f,   64.0f, 0.990f, 0.4000f, 250.0f, 0.00000f,  0.00000f,  0.00000f,  0.00000f,  0.00000f,  0.00000f,  1.00000f,  1.00000f,   0.00f,  0.00f,   0.00f,  0.00f, 0.00f, 26701,   0,   0, 0, 1500, 1.00f, 42u,  1u, 32u, 0u, 250.0f, 1.0000f, 0.00000f,  0.00000f,  0.00000f,  0.00000f, 0.00000f, 0.00000f, 0.30f, 0.30f,    0 }, \
  /*  1 CS2_WPN_GLOCK        */ {  30.0f, 0.9400f, 4.000f, 4096.0f, 0.850f, 0.1500f, 240.0f, 0.00200f,  0.00560f,  0.00420f,  0.01000f,  0.05600f,  0.08787f,  0.20000f,  0.20000f,  18.00f,  0.00f,   0.00f, 20.00f, 2.20f,  4484,  20, 120, 0,  300, 1.00f,  4u,  1u,  2u, 0u, 240.0f, 0.3000f, 0.01500f,  0.00560f,  0.00300f,  0.04500f, 0.00018f, 0.13700f, 0.50f, 0.65f,  200 }, \
  /*  2 CS2_WPN_USPS         */ {  35.0f, 1.0100f, 4.000f, 4096.0f, 0.910f, 0.1700f, 240.0f, 0.00250f,  0.00490f,  0.00368f,  0.01387f,  0.07100f,  0.09448f,  0.34953f,  0.29128f,  29.00f,  0.00f,   0.00f,  0.00f, 2.20f,  5426,  12,  24, 0,  300, 1.00f, 61u,  1u,  1u, 0u, 240.0f, 0.1700f, 0.00150f,  0.00490f,  0.00368f,  0.05200f, 0.00019f, 0.13832f, 0.50f, 0.65f,  200 }, \
  /*  3 CS2_WPN_DEAGLE       */ {  53.0f, 1.8640f, 3.900f, 4096.0f, 0.850f, 0.2250f, 230.0f, 0.00200f,  0.00420f,  0.00218f,  0.04810f,  0.07223f,  0.04055f,  0.81120f,  0.44993f,  48.20f, 18.00f,   0.00f, 60.00f, 2.20f,  1454,   7,  35, 0,  300, 2.00f,  1u,  1u,  0u, 0u, 230.0f, 0.2250f, 0.00200f,  0.00420f,  0.00218f,  0.07223f, 0.00004f, 0.15200f, 0.40f, 0.55f,  700 }, \
  /*  4 CS2_WPN_AK47         */ {  36.0f, 1.5500f, 4.000f, 8192.0f, 0.980f, 0.1000f, 215.0f, 0.00060f,  0.00641f,  0.00481f,  0.17506f,  0.00780f,  0.14076f,  0.36800f,  0.30526f,  30.00f,  0.00f,   0.00f, 70.00f, 2.50f,   223,  30,  90, 1,  300, 2.00f,  7u,  1u,  0u, 0u, 215.0f, 0.1000f, 0.00060f,  0.00641f,  0.00481f,  0.00780f, 0.00024f, 0.14000f, 0.40f, 0.55f, 2700 }, \
  /*  5 CS2_WPN_M4A4         */ {  33.0f, 1.4000f, 4.000f, 8192.0f, 0.970f, 0.0900f, 225.0f, 0.00060f,  0.00490f,  0.00410f,  0.13788f,  0.00700f,  0.09727f,  0.33894f,  0.24210f,  23.00f,  0.00f,   0.00f, 70.00f, 3.10f, 38965,  30,  90, 1,  300, 2.00f, 16u,  1u,  0u, 0u, 225.0f, 0.0900f, 0.00045f,  0.00490f,  0.00368f,  0.00634f, 0.00019f, 0.11099f, 0.40f, 0.55f, 2900 }, \
  /*  6 CS2_WPN_AWP          */ { 115.0f, 1.9500f, 4.000f, 8192.0f, 0.990f, 1.4550f, 200.0f, 0.00020f,  0.08080f,  0.06060f,  0.17648f,  0.05385f,  0.13383f,  0.34539f,  0.24671f,  78.00f, 15.00f,   0.00f, 20.00f, 3.67f,  4100,   5,  30, 0,  100, 2.50f,  9u,  1u, 28u, 0u, 100.0f, 1.4550f, 0.00020f,  0.00200f,  0.00150f,  0.05385f, 0.00031f, 0.13650f, 0.35f, 0.40f, 4750 }, \
  /*  7 CS2_WPN_C4           */ {   0.0f, 1.0000f, 4.000f,    0.0f, 0.990f, 0.1500f, 250.0f, 0.00000f,  0.00000f,  0.00000f,  0.00000f,  0.00000f,  0.00000f,  1.00000f,  1.00000f,   0.00f,  0.00f,   0.00f,  0.00f, 0.00f, 39693,   0,   0, 0,  300, 1.00f, 49u,  1u,  0u, 0u, 250.0f, 0.3000f, 0.00000f,  0.00000f,  0.00000f,  0.00000f, 0.00000f, 0.00000f, 1.00f, 1.00f,    0 }, \
  /*  8 CS2_WPN_M4A1S        */ {  38.0f, 1.4000f, 3.475f, 8192.0f, 0.940f, 0.1000f, 225.0f, 0.00060f,  0.00490f,  0.00410f,  0.09288f,  0.01200f,  0.09970f,  0.33894f,  0.24210f,  25.00f,  3.00f,   0.00f, 65.00f, 3.10f, 38965,  20,  80, 1,  300, 2.00f, 60u,  1u,  1u, 0u, 225.0f, 0.1000f, 0.00050f,  0.00490f,  0.00410f,  0.00700f, 0.00020f, 0.11099f, 0.40f, 0.40f, 2900 }, \
  /*  9 CS2_WPN_GALIL        */ {  30.0f, 1.5500f, 4.000f, 8192.0f, 0.980f, 0.0900f, 215.0f, 0.00060f,  0.00877f,  0.00658f,  0.12356f,  0.00700f,  0.14978f,  0.30000f,  0.15000f,  21.00f,  1.00f,   0.00f, 70.00f, 3.00f, 51191,  35,  90, 1,  300, 2.00f, 13u,  1u,  0u, 0u, 215.0f, 0.0900f, 0.00060f,  0.00778f,  0.00484f,  0.00585f, 0.00026f, 0.11358f, 0.40f, 0.55f, 1800 }, \
  /* 10 CS2_WPN_FAMAS        */ {  30.0f, 1.4000f, 4.000f, 8192.0f, 0.960f, 0.0900f, 220.0f, 0.00060f,  0.00759f,  0.00550f,  0.09934f,  0.00605f,  0.11039f,  0.25000f,  0.12000f,  20.00f,  1.00f,   0.00f, 60.00f, 3.30f, 39623,  25,  90, 1,  300, 2.00f, 10u,  1u,  2u, 0u, 220.0f, 0.0900f, 0.00060f,  0.00369f,  0.00325f,  0.00335f, 0.00020f, 0.11872f, 0.40f, 0.55f, 1950 }, \
  /* 11 CS2_WPN_MP9          */ {  26.0f, 1.2000f, 4.000f, 3600.0f, 0.870f, 0.0700f, 240.0f, 0.00060f,  0.00900f,  0.00800f,  0.02904f,  0.00370f,  0.05000f,  0.25789f,  0.18421f,  21.00f,  1.00f,   0.00f, 70.00f, 2.10f, 50729,  30, 120, 1,  600, 1.00f, 34u,  1u,  0u, 0u, 240.0f, 0.0700f, 0.00060f,  0.00900f,  0.00800f,  0.00370f, 0.00006f, 0.14891f, 0.00f, 0.00f, 1250 }, \
  /* 12 CS2_WPN_MAC10        */ {  29.0f, 1.1500f, 4.000f, 3600.0f, 0.800f, 0.0750f, 240.0f, 0.00060f,  0.01330f,  0.00998f,  0.01399f,  0.00476f,  0.03330f,  0.39973f,  0.28552f,  18.00f,  1.00f,   0.00f, 70.00f, 2.60f, 34079,  30, 100, 1,  600, 1.00f, 17u,  1u,  0u, 0u, 240.0f, 0.0750f, 0.00060f,  0.01330f,  0.00998f,  0.00476f, 0.00007f, 0.03426f, 0.00f, 0.00f, 1050 }, \
  /* 13 CS2_WPN_FIVESEVEN    */ {  32.0f, 1.8230f, 4.000f, 4096.0f, 0.810f, 0.1500f, 240.0f, 0.00200f,  0.00910f,  0.00683f,  0.04000f,  0.02500f,  0.08970f,  0.20000f,  0.20000f,  25.00f,  4.00f,   0.00f,  5.00f, 2.20f, 33244,  20, 100, 0,  300, 1.00f,  3u,  1u,  0u, 0u, 240.0f, 0.3000f, 0.00200f,  0.00910f,  0.00683f,  0.03245f, 0.00019f, 0.13800f, 0.50f, 0.65f,  500 }, \
  /* 14 CS2_WPN_P250         */ {  38.0f, 1.2800f, 4.000f, 4096.0f, 0.900f, 0.1500f, 240.0f, 0.00200f,  0.00910f,  0.00683f,  0.02000f,  0.05245f,  0.09296f,  0.34539f,  0.28782f,  26.00f,  3.00f,   0.00f, 10.00f, 2.20f,  9788,  13,  26, 0,  300, 1.00f, 36u,  1u,  0u, 0u, 240.0f, 0.3000f, 0.00200f,  0.00910f,  0.00683f,  0.05245f, 0.00019f, 0.13800f, 0.50f, 0.65f,  300 }, \
  /* 15 CS2_WPN_TEC9         */ {  33.0f, 1.8120f, 4.000f, 4096.0f, 0.790f, 0.1200f, 240.0f, 0.00200f,  0.00490f,  0.00368f,  0.00381f,  0.04500f,  0.07978f,  0.39100f,  0.31500f,  23.00f,  3.00f,   0.00f, 60.00f, 2.50f,   789,  18,  90, 0,  300, 1.00f, 30u,  1u,  0u, 0u, 240.0f, 0.1200f, 0.00180f,  0.00903f,  0.00727f,  0.03688f, 0.00021f, 0.12060f, 0.50f, 0.65f,  500 }, \
  /* 16 CS2_WPN_SSG08        */ {  88.0f, 1.7000f, 4.000f, 8192.0f, 0.980f, 1.2500f, 230.0f, 0.00028f,  0.03170f,  0.02378f,  0.12345f,  0.02292f,  0.00572f,  0.14210f,  0.05578f,  33.00f, 15.00f,   0.00f, 20.00f, 3.70f,  1278,  10,  90, 0,  300, 2.50f, 40u,  1u, 28u, 0u, 230.0f, 1.2500f, 0.00023f,  0.00300f,  0.00280f,  0.02292f, 0.00021f, 0.09549f, 0.35f, 0.40f, 1700 }, \
  /* 17 CS2_WPN_GRENADE      */ {  99.0f, 1.2000f, 4.000f,  350.0f, 0.990f, 0.1500f, 245.0f, 0.00000f,  0.00000f,  0.00000f,  0.00000f,  0.00000f,  0.00000f,  1.00000f,  1.00000f,   0.00f,  0.00f,   0.00f,  0.00f, 0.00f, 52132,   0,   0, 0,  300, 1.00f, 44u,  1u,  0u, 0u, 245.0f, 0.3000f, 0.00000f,  0.00000f,  0.00000f,  0.00000f, 0.00000f, 0.00000f, 0.30f, 0.10f,  300 }, \
  /* 18 CS2_WPN_P2000        */ {  35.0f, 1.0100f, 4.000f, 4096.0f, 0.910f, 0.1700f, 240.0f, 0.00200f,  0.00490f,  0.00368f,  0.01300f,  0.05000f,  0.09448f,  0.34953f,  0.29128f,  26.00f,  0.00f,   0.00f,  0.00f, 2.20f,  5426,  13,  52, 0,  300, 1.00f, 32u,  1u,  0u, 0u, 240.0f, 0.1700f, 0.00150f,  0.00490f,  0.00368f,  0.01315f, 0.00019f, 0.13832f, 0.50f, 0.65f,  200 }, \
  /* 19 CS2_WPN_ELITE        */ {  38.0f, 1.1500f, 4.000f, 4096.0f, 0.790f, 0.1200f, 240.0f, 0.00200f,  0.00700f,  0.00525f,  0.01785f,  0.01116f,  0.15842f,  0.52499f,  0.43749f,  27.00f,  4.00f,   0.00f, 20.00f, 3.80f, 24563,  30, 120, 0,  300, 1.00f,  2u,  1u,  0u, 0u, 240.0f, 0.1200f, 0.00200f,  0.01000f,  0.00750f,  0.01196f, 0.00026f, 0.10200f, 0.50f, 0.65f,  300 }, \
  /* 20 CS2_WPN_CZ75A        */ {  31.0f, 1.5530f, 4.000f, 4096.0f, 0.850f, 0.1000f, 240.0f, 0.00300f,  0.01043f,  0.00760f,  0.01341f,  0.03500f,  0.09296f,  0.24250f,  0.22750f,  31.00f,  6.00f,   0.00f, 120.00f, 2.70f,  9788,  12,  12, 1,  300, 1.00f, 63u,  1u,  0u, 0u, 240.0f, 0.1000f, 0.00300f,  0.01043f,  0.00760f,  0.02500f, 0.00019f, 0.13800f, 0.50f, 0.65f,  500 }, \
  /* 21 CS2_WPN_REVOLVER     */ {  86.0f, 1.8640f, 4.000f, 4096.0f, 0.940f, 0.5000f, 180.0f, 0.00052f,  0.00200f,  0.00100f,  0.00650f,  0.05000f,  0.05323f,  0.90000f,  0.70000f,  20.00f,  0.00f,   0.00f, 40.00f, 2.30f, 12345,   8,   8, 1,  300, 2.00f, 64u,  1u,  0u, 0u, 220.0f, 0.4000f, 0.06800f,  0.01200f,  0.00500f,  0.05500f, 0.00013f, 0.01200f, 0.40f, 0.40f,  600 }, \
  /* 22 CS2_WPN_MP7          */ {  30.0f, 1.2500f, 4.000f, 3600.0f, 0.870f, 0.0800f, 220.0f, 0.00060f,  0.01000f,  0.00850f,  0.01986f,  0.00218f,  0.05960f,  0.43749f,  0.31249f,  16.00f,  1.00f,   0.00f, 70.00f, 3.10f, 61649,  30, 120, 1,  600, 1.00f, 33u,  1u,  0u, 0u, 220.0f, 0.0800f, 0.00060f,  0.01000f,  0.00850f,  0.00218f, 0.00012f, 0.05756f, 0.00f, 0.00f, 1400 }, \
  /* 23 CS2_WPN_MP5SD        */ {  28.0f, 1.2500f, 4.000f, 3600.0f, 0.870f, 0.0800f, 235.0f, 0.00060f,  0.01000f,  0.00850f,  0.03000f,  0.00218f,  0.05960f,  0.43749f,  0.31249f,  16.00f,  1.00f,   0.00f, 70.00f, 2.94f, 61649,  30, 120, 1,  600, 1.00f, 23u,  1u,  1u, 0u, 220.0f, 0.0800f, 0.00060f,  0.01000f,  0.00850f,  0.00218f, 0.00012f, 0.05756f, 0.00f, 0.00f, 1400 }, \
  /* 24 CS2_WPN_UMP45        */ {  35.0f, 1.3000f, 4.000f, 3700.0f, 0.750f, 0.0900f, 230.0f, 0.00100f,  0.01343f,  0.01007f,  0.02876f,  0.00342f,  0.03725f,  0.34999f,  0.24999f,  23.00f,  1.00f,   0.00f, 40.00f, 3.50f, 59299,  25, 100, 1,  600, 1.00f, 24u,  1u,  0u, 0u, 230.0f, 0.0900f, 0.00100f,  0.01343f,  0.01007f,  0.00342f, 0.00009f, 0.04235f, 0.00f, 0.00f, 1200 }, \
  /* 25 CS2_WPN_P90          */ {  26.0f, 1.3800f, 4.000f, 3700.0f, 0.860f, 0.0700f, 230.0f, 0.00100f,  0.01365f,  0.01024f,  0.03100f,  0.00285f,  0.09008f,  0.37210f,  0.26578f,  16.00f,  1.00f,   0.00f, 70.00f, 3.30f,  6213,  50, 100, 1,  300, 1.00f, 19u,  1u,  0u, 0u, 230.0f, 0.0700f, 0.00100f,  0.01365f,  0.01024f,  0.00285f, 0.00008f, 0.13217f, 0.00f, 0.00f, 2350 }, \
  /* 26 CS2_WPN_BIZON        */ {  27.0f, 1.2600f, 4.000f, 3600.0f, 0.800f, 0.0800f, 240.0f, 0.00100f,  0.01400f,  0.01050f,  0.02757f,  0.00288f,  0.03347f,  0.33157f,  0.23684f,  18.00f,  1.00f,   0.00f, 70.00f, 2.40f, 36387,  64, 120, 1,  600, 1.00f, 26u,  1u,  0u, 0u, 240.0f, 0.0800f, 0.00100f,  0.01400f,  0.01050f,  0.00288f, 0.00008f, 0.16965f, 0.00f, 0.00f, 1300 }, \
  /* 27 CS2_WPN_NOVA         */ {  26.0f, 1.0000f, 4.000f, 3000.0f, 0.700f, 0.8800f, 220.0f, 0.04000f,  0.00700f,  0.00525f,  0.03675f,  0.00972f,  0.12631f,  0.46052f,  0.32894f, 143.00f, 22.00f,   0.00f, 20.00f, 0.50f,  7763,   8,  32, 0,  900, 1.00f, 35u,  9u,  0u, 0u, 220.0f, 0.8800f, 0.04000f,  0.00700f,  0.00525f,  0.00972f, 0.00024f, 0.07875f, 0.40f, 0.45f, 1050 }, \
  /* 28 CS2_WPN_XM1014       */ {  20.0f, 1.6000f, 4.000f, 3000.0f, 0.700f, 0.3500f, 215.0f, 0.03800f,  0.00700f,  0.00525f,  0.03603f,  0.00883f,  0.13083f,  0.50657f,  0.36184f,  80.00f, 20.00f,   0.00f, 20.00f, 0.50f, 24862,   7,  32, 1,  600, 1.00f, 25u,  6u,  0u, 0u, 215.0f, 0.3500f, 0.03800f,  0.00700f,  0.00525f,  0.00883f, 0.00023f, 0.07721f, 0.40f, 0.45f, 2000 }, \
  /* 29 CS2_WPN_MAG7         */ {  30.0f, 1.5000f, 4.000f, 1400.0f, 0.450f, 0.8500f, 225.0f, 0.04000f,  0.00700f,  0.00525f,  0.01599f,  0.01119f,  0.05009f,  0.39973f,  0.28552f, 165.00f, 25.00f,   0.00f, 20.00f, 2.40f, 12518,   5,  32, 0,  900, 1.00f, 27u,  8u,  0u, 0u, 225.0f, 0.8500f, 0.04000f,  0.00700f,  0.00525f,  0.01119f, 0.00010f, 0.13426f, 0.40f, 0.45f, 1300 }, \
  /* 30 CS2_WPN_SAWEDOFF     */ {  32.0f, 1.5000f, 4.000f, 1400.0f, 0.450f, 0.8500f, 210.0f, 0.06200f,  0.00700f,  0.00525f,  0.01680f,  0.00972f,  0.05770f,  0.46052f,  0.32894f, 143.00f, 22.00f,   0.00f, 20.00f, 0.50f,  1089,   7,  32, 0,  900, 1.00f, 29u,  8u,  0u, 0u, 210.0f, 0.8500f, 0.06200f,  0.00700f,  0.00525f,  0.00972f, 0.00011f, 0.03600f, 0.40f, 0.45f, 1100 }, \
  /* 31 CS2_WPN_M249         */ {  32.0f, 1.6000f, 4.000f, 8192.0f, 0.970f, 0.0800f, 195.0f, 0.00200f,  0.00770f,  0.00534f,  0.15625f,  0.00356f,  0.27947f,  0.82893f,  0.59209f,  25.00f,  2.00f,   0.00f, 50.00f, 5.70f, 50310, 100, 200, 1,  300, 2.00f, 14u,  1u,  0u, 0u, 195.0f, 0.0800f, 0.00200f,  0.00770f,  0.00534f,  0.00356f, 0.00040f, 0.13281f, 0.40f, 0.55f, 5200 }, \
  /* 32 CS2_WPN_NEGEV        */ {  35.0f, 1.4200f, 4.000f, 8192.0f, 0.970f, 0.0750f, 150.0f, 0.00200f,  0.01017f,  0.00763f,  0.15914f,  0.03000f,  0.29223f,  0.30000f,  0.25000f,  20.00f,  2.00f,   0.00f,  0.00f, 5.70f, 57966, 150, 300, 1,  300, 2.00f, 28u,  1u,  0u, 0u, 150.0f, 0.0750f, 0.00200f,  0.01017f,  0.00763f,  0.00337f, 0.00041f, 0.13643f, 0.40f, 0.55f, 1700 }, \
  /* 33 CS2_WPN_SG553        */ {  30.0f, 2.0000f, 4.000f, 8192.0f, 0.980f, 0.1100f, 210.0f, 0.00060f,  0.00581f,  0.00381f,  0.13601f,  0.00795f,  0.10900f,  0.45289f,  0.37920f,  28.00f,  2.00f,   0.00f, 60.00f, 2.80f, 43500,  30,  90, 1,  300, 2.00f, 39u,  1u,  4u, 0u, 150.0f, 0.1100f, 0.00030f,  0.00381f,  0.00305f,  0.00920f, 0.00019f, 0.08366f, 0.40f, 0.55f, 3000 }, \
  /* 34 CS2_WPN_AUG          */ {  28.0f, 1.8000f, 4.000f, 8192.0f, 0.980f, 0.1000f, 220.0f, 0.00050f,  0.00490f,  0.00368f,  0.13545f,  0.00729f,  0.10599f,  0.42973f,  0.30552f,  24.00f,  0.00f,   0.00f, 60.00f, 3.80f, 24204,  30,  90, 1,  300, 2.00f,  8u,  1u,  4u, 0u, 150.0f, 0.1000f, 0.00030f,  0.00368f,  0.00311f,  0.00729f, 0.00021f, 0.11004f, 0.40f, 0.55f, 3300 }, \
  /* 35 CS2_WPN_G3SG1        */ {  80.0f, 1.6500f, 4.000f, 8192.0f, 0.980f, 0.2500f, 215.0f, 0.00030f,  0.02580f,  0.01935f,  0.15048f,  0.01861f,  0.15377f,  0.54433f,  0.38881f,  30.00f,  4.00f,   0.00f, 30.00f, 4.70f, 29908,  20,  90, 1,  300, 2.50f, 11u,  1u, 12u, 0u, 120.0f, 0.2500f, 0.00030f,  0.00200f,  0.00150f,  0.01861f, 0.00026f, 0.11639f, 0.50f, 0.65f, 5000 }, \
  /* 36 CS2_WPN_SCAR20       */ {  80.0f, 1.6500f, 4.000f, 8192.0f, 0.980f, 0.2500f, 215.0f, 0.00030f,  0.02580f,  0.01935f,  0.15048f,  0.01861f,  0.15377f,  0.54433f,  0.38881f,  31.00f,  4.00f,   0.00f, 30.00f, 3.10f, 19364,  20,  90, 1,  300, 2.50f, 38u,  1u, 12u, 0u, 120.0f, 0.2500f, 0.00030f,  0.00200f,  0.00150f,  0.01861f, 0.00026f, 0.11639f, 0.35f, 0.40f, 5000 }, \
  /* 37 CS2_WPN_TASER        */ { 500.0f, 2.0000f, 4.000f,  183.0f, 0.990f, 1.0000f, 230.0f, 0.00000f,  0.06000f,  0.05000f,  0.01300f,  0.05000f,  0.01000f,  0.00000f,  0.00000f,   0.00f,  0.00f,   0.00f,  0.00f, 0.00f,   687,   1,   0, 0,  100, 0.00f, 31u,  1u, 64u, 0u, 230.0f, 0.3000f, 0.00000f,  0.06000f,  0.05000f,  0.05000f, 0.00010f, 0.01000f, 0.50f, 0.65f,  200 }, \
  /* 38 CS2_WPN_FLASHBANG    */ {  50.0f, 1.0000f, 4.000f, 4096.0f, 0.990f, 0.1500f, 245.0f, 0.00000f,  0.00000f,  0.00000f,  0.00000f,  0.00000f,  0.00000f,  1.00000f,  1.00000f,   0.00f,  0.00f,   0.00f,  0.00f, 0.00f,     0,   0,   0, 0,  300, 1.00f, 43u,  1u,  0u, 0u, 245.0f, 0.3000f, 0.00000f,  0.00000f,  0.00000f,  0.00000f, 0.00000f, 0.00000f, 1.00f, 1.00f,  200 }, \
  /* 39 CS2_WPN_SMOKEGRENADE */ {  50.0f, 1.0000f, 4.000f, 4096.0f, 0.990f, 0.1500f, 245.0f, 0.00000f,  0.00000f,  0.00000f,  0.00000f,  0.00000f,  0.00000f,  1.00000f,  1.00000f,   0.00f,  0.00f,   0.00f,  0.00f, 0.00f,     0,   0,   0, 0,  300, 0.00f, 45u,  1u,  0u, 0u, 245.0f, 0.3000f, 0.00000f,  0.00000f,  0.00000f,  0.00000f, 0.00000f, 0.00000f, 1.00f, 1.00f,  300 }, \
  /* 40 CS2_WPN_MOLOTOV      */ {  40.0f, 1.8000f, 4.000f, 4096.0f, 0.990f, 0.1500f, 245.0f, 0.00000f,  0.00000f,  0.00000f,  0.00000f,  0.00000f,  0.00000f,  1.00000f,  1.00000f,   0.00f,  0.00f,   0.00f,  0.00f, 0.00f,     0,   0,   0, 0,  300, 1.00f, 46u,  1u,  0u, 0u, 245.0f, 0.3000f, 0.00000f,  0.00000f,  0.00000f,  0.00000f, 0.00000f, 0.00000f, 1.00f, 1.00f,  400 }, \
  /* 41 CS2_WPN_INCGRENADE   */ {  40.0f, 1.4750f, 4.000f, 4096.0f, 0.990f, 0.1500f, 245.0f, 0.00000f,  0.00000f,  0.00000f,  0.00000f,  0.00000f,  0.00000f,  1.00000f,  1.00000f,   0.00f,  0.00f,   0.00f,  0.00f, 0.00f,     0,   0,   0, 0,  300, 1.00f, 48u,  1u,  0u, 0u, 245.0f, 0.3000f, 0.00000f,  0.00000f,  0.00000f,  0.00000f, 0.00000f, 0.00000f, 0.70f, 0.80f,  500 }, \
  /* 42 CS2_WPN_DECOY        */ {  50.0f, 1.0000f, 4.000f, 4096.0f, 0.990f, 0.1500f, 245.0f, 0.00000f,  0.00000f,  0.00000f,  0.00000f,  0.00000f,  0.00000f,  1.00000f,  1.00000f,   0.00f,  0.00f,   0.00f,  0.00f, 0.00f,     0,   0,   0, 0,  300, 1.00f, 47u,  1u,  0u, 0u, 245.0f, 0.3000f, 0.00000f,  0.00000f,  0.00000f,  0.00000f, 0.00000f, 0.00000f, 1.00f, 1.00f,   50 }, \
}

/* Mode-1 ("alt": scoped / burst / silencer-off) recoil from vdata [1] entries:
 * { recoil_mag, recoil_mag_var, recoil_angle, recoil_angle_var }. */
#define CS2_RECOIL_ALT_INIT { \
  /*  0 CS2_WPN_KNIFE        */ {   0.00f,  0.00f,   0.00f,  0.00f }, \
  /*  1 CS2_WPN_GLOCK        */ {  30.00f,  5.00f,   0.00f, 20.00f }, \
  /*  2 CS2_WPN_USPS         */ {  23.00f,  0.00f,   0.00f,  0.00f }, \
  /*  3 CS2_WPN_DEAGLE       */ {  48.20f, 18.00f,   0.00f, 60.00f }, \
  /*  4 CS2_WPN_AK47         */ {  30.00f,  0.00f,   0.00f, 70.00f }, \
  /*  5 CS2_WPN_M4A4         */ {  23.00f,  0.00f,   0.00f, 70.00f }, \
  /*  6 CS2_WPN_AWP          */ {  25.00f,  2.00f,   0.00f, 20.00f }, \
  /*  7 CS2_WPN_C4           */ {   0.00f,  0.00f,   0.00f,  0.00f }, \
  /*  8 CS2_WPN_M4A1S        */ {  21.00f,  0.00f,   0.00f, 65.00f }, \
  /*  9 CS2_WPN_GALIL        */ {  21.00f,  1.00f,   0.00f, 70.00f }, \
  /* 10 CS2_WPN_FAMAS        */ {  20.00f,  1.00f,   0.00f, 50.00f }, \
  /* 11 CS2_WPN_MP9          */ {  21.00f,  1.00f,   0.00f, 70.00f }, \
  /* 12 CS2_WPN_MAC10        */ {  18.00f,  1.00f,   0.00f, 70.00f }, \
  /* 13 CS2_WPN_FIVESEVEN    */ {  25.00f,  4.00f,   0.00f,  5.00f }, \
  /* 14 CS2_WPN_P250         */ {  26.00f,  3.00f,   0.00f, 10.00f }, \
  /* 15 CS2_WPN_TEC9         */ {  23.00f,  3.00f,   0.00f, 60.00f }, \
  /* 16 CS2_WPN_SSG08        */ {  25.00f,  2.00f,   0.00f, 20.00f }, \
  /* 17 CS2_WPN_GRENADE      */ {   0.00f,  0.00f,   0.00f,  0.00f }, \
  /* 18 CS2_WPN_P2000        */ {  26.00f,  0.00f,   0.00f,  0.00f }, \
  /* 19 CS2_WPN_ELITE        */ {  27.00f,  4.00f,   0.00f, 20.00f }, \
  /* 20 CS2_WPN_CZ75A        */ {  27.00f, 12.00f,   0.00f, 180.00f }, \
  /* 21 CS2_WPN_REVOLVER     */ {  45.00f,  6.00f,   3.00f, 50.00f }, \
  /* 22 CS2_WPN_MP7          */ {  16.00f,  1.00f,   0.00f, 70.00f }, \
  /* 23 CS2_WPN_MP5SD        */ {  16.00f,  1.00f,   0.00f, 70.00f }, \
  /* 24 CS2_WPN_UMP45        */ {  23.00f,  1.00f,   0.00f, 40.00f }, \
  /* 25 CS2_WPN_P90          */ {  16.00f,  1.00f,   0.00f, 70.00f }, \
  /* 26 CS2_WPN_BIZON        */ {  18.00f,  1.00f,   0.00f, 70.00f }, \
  /* 27 CS2_WPN_NOVA         */ { 143.00f, 22.00f,   0.00f, 20.00f }, \
  /* 28 CS2_WPN_XM1014       */ {  80.00f, 20.00f,   0.00f, 20.00f }, \
  /* 29 CS2_WPN_MAG7         */ { 165.00f, 25.00f,   0.00f, 20.00f }, \
  /* 30 CS2_WPN_SAWEDOFF     */ { 143.00f, 22.00f,   0.00f, 20.00f }, \
  /* 31 CS2_WPN_M249         */ {  25.00f,  2.00f,   0.00f, 50.00f }, \
  /* 32 CS2_WPN_NEGEV        */ {  20.00f,  2.00f,   0.00f,  0.00f }, \
  /* 33 CS2_WPN_SG553        */ {  19.00f,  2.00f,   0.00f, 60.00f }, \
  /* 34 CS2_WPN_AUG          */ {  16.00f,  0.00f,   0.00f, 60.00f }, \
  /* 35 CS2_WPN_G3SG1        */ {  30.00f,  4.00f,   0.00f, 30.00f }, \
  /* 36 CS2_WPN_SCAR20       */ {  31.00f,  4.00f,   0.00f, 30.00f }, \
  /* 37 CS2_WPN_TASER        */ {   0.00f,  0.00f,   0.00f,  0.00f }, \
  /* 38 CS2_WPN_FLASHBANG    */ {   0.00f,  0.00f,   0.00f,  0.00f }, \
  /* 39 CS2_WPN_SMOKEGRENADE */ {   0.00f,  0.00f,   0.00f,  0.00f }, \
  /* 40 CS2_WPN_MOLOTOV      */ {   0.00f,  0.00f,   0.00f,  0.00f }, \
  /* 41 CS2_WPN_INCGRENADE   */ {   0.00f,  0.00f,   0.00f,  0.00f }, \
  /* 42 CS2_WPN_DECOY        */ {   0.00f,  0.00f,   0.00f,  0.00f }, \
}

static const CS2WeaponSpec CS2_WEAPONS[CS2_MAX_WEAPONS] = CS2_WEAPON_TABLE_INIT;
static const float CS2_RECOIL_ALT[CS2_MAX_WEAPONS][4] = CS2_RECOIL_ALT_INIT;

#ifdef __CUDACC__
static __constant__ CS2WeaponSpec CS2_WEAPONS_DEV[CS2_MAX_WEAPONS] = CS2_WEAPON_TABLE_INIT;
static __constant__ float CS2_RECOIL_ALT_DEV[CS2_MAX_WEAPONS][4] = CS2_RECOIL_ALT_INIT;
#endif

static inline CS2_HD const CS2WeaponSpec* cs2_weapon_spec(int id) {
    if (id < 0 || id >= CS2_MAX_WEAPONS) id = CS2_WPN_KNIFE;
#ifdef __CUDA_ARCH__
    return &CS2_WEAPONS_DEV[id];
#else
    return &CS2_WEAPONS[id];
#endif
}

/* =========================================================================
 * Valve CUniformRandomStream (vstdlib/random.cpp), verbatim semantics.
 * ========================================================================= */
#define CS2_URS_IA   16807
#define CS2_URS_IM   2147483647
#define CS2_URS_IQ   127773
#define CS2_URS_IR   2836
#define CS2_URS_NTAB 32
#define CS2_URS_NDIV (1 + (CS2_URS_IM - 1) / CS2_URS_NTAB)
#define CS2_URS_AM   (1.0 / CS2_URS_IM)
#define CS2_URS_EPS  1.2e-7
#define CS2_URS_RNMX (1.0 - CS2_URS_EPS)

typedef struct {
    int32_t idum;
    int32_t iy;
    int32_t iv[CS2_URS_NTAB];
} CS2UniformRandomStream;

static inline CS2_HD void cs2_urs_set_seed(CS2UniformRandomStream* s, int32_t seed) {
    s->idum = (seed < 0) ? seed : -seed;
    s->iy = 0;
}

static inline CS2_HD int32_t cs2_urs_generate(CS2UniformRandomStream* s) {
    int32_t j, k;
    if (s->idum <= 0 || !s->iy) {
        if (-(s->idum) < 1) s->idum = 1;
        else s->idum = -(s->idum);
        for (j = CS2_URS_NTAB + 7; j >= 0; j--) {
            k = s->idum / CS2_URS_IQ;
            s->idum = CS2_URS_IA * (s->idum - k * CS2_URS_IQ) - CS2_URS_IR * k;
            if (s->idum < 0) s->idum += CS2_URS_IM;
            if (j < CS2_URS_NTAB) s->iv[j] = s->idum;
        }
        s->iy = s->iv[0];
    }
    k = s->idum / CS2_URS_IQ;
    s->idum = CS2_URS_IA * (s->idum - k * CS2_URS_IQ) - CS2_URS_IR * k;
    if (s->idum < 0) s->idum += CS2_URS_IM;
    j = s->iy / CS2_URS_NDIV;
    j &= CS2_URS_NTAB - 1; /* Valve clamps an (impossible) overrun the same way */
    s->iy = s->iv[j];
    s->iv[j] = s->idum;
    return s->iy;
}

/* float in [lo, hi): fl = (float)(AM * n) in double, clamp to RNMX, then (fl * (hi - lo)) + lo in float. */
static inline CS2_HD float cs2_urs_float(CS2UniformRandomStream* s, float lo, float hi) {
    float fl = (float)(CS2_URS_AM * (double)cs2_urs_generate(s));
    if ((double)fl > CS2_URS_RNMX) fl = (float)CS2_URS_RNMX;
    return (fl * (hi - lo)) + lo;
}

/* =========================================================================
 * Valve CCSWeaponInfo::GenerateRecoilTable (64 shots x 2 modes).
 *   weapon_recoil_variance = 0.55 (Lerp smoothing, full-auto only, j > 0)
 *   weapon_recoil_suppression_shots = 4, weapon_recoil_suppression_factor = 0.75 (full-auto only)
 * The stream is re-seeded with m_nRecoilSeed at the start of each mode.
 * ========================================================================= */
#define CS2_RECOIL_TABLE_LEN          64
#define CS2_RECOIL_VARIANCE           0.55f
#define CS2_RECOIL_SUPPRESSION_SHOTS  4
#define CS2_RECOIL_SUPPRESSION_FACTOR 0.75f

static inline CS2_HD float cs2_lerpf(float t, float a, float b) { return a + (b - a) * t; } /* Valve Lerp(t, A, B) */

static inline CS2_HD void cs2_recoil_mode_params(int wid, int mode, float* mag, float* mag_var, float* ang, float* ang_var) {
    const CS2WeaponSpec* w = cs2_weapon_spec(wid);
    if (mode == 0) { *mag = w->recoil_mag; *mag_var = w->recoil_mag_var; *ang = w->recoil_angle; *ang_var = w->recoil_angle_var; return; }
    if (wid < 0 || wid >= CS2_MAX_WEAPONS) wid = CS2_WPN_KNIFE;
#ifdef __CUDA_ARCH__
    const float* a = CS2_RECOIL_ALT_DEV[wid];
#else
    const float* a = CS2_RECOIL_ALT[wid];
#endif
    *mag = a[0]; *mag_var = a[1]; *ang = a[2]; *ang_var = a[3];
}

/* Generates entries [0, n) of weapon wid's recoil table in `mode` (n <= 64). Either output may be NULL. */
static inline CS2_HD void cs2_generate_recoil_table(int wid, int mode, int n, float* out_angle, float* out_mag) {
    const CS2WeaponSpec* w = cs2_weapon_spec(wid);
    float rmag, rmag_var, rang, rang_var;
    cs2_recoil_mode_params(wid, mode, &rmag, &rmag_var, &rang, &rang_var);
    CS2UniformRandomStream rs;
    cs2_urs_set_seed(&rs, w->recoil_seed);
    float fAngle = 0.0f, fMagnitude = 0.0f;
    if (n > CS2_RECOIL_TABLE_LEN) n = CS2_RECOIL_TABLE_LEN;
    for (int j = 0; j < n; ++j) {
        /* separate statements: Valve draws angle first, then magnitude */
        float fAngleNew = rang + cs2_urs_float(&rs, -rang_var, +rang_var);
        float fMagnitudeNew = rmag + cs2_urs_float(&rs, -rmag_var, +rmag_var);
        if (w->full_auto && j > 0) {
            fAngle = cs2_lerpf(CS2_RECOIL_VARIANCE, fAngle, fAngleNew);
            fMagnitude = cs2_lerpf(CS2_RECOIL_VARIANCE, fMagnitude, fMagnitudeNew);
        } else {
            fAngle = fAngleNew;
            fMagnitude = fMagnitudeNew;
        }
        if (w->full_auto && j < CS2_RECOIL_SUPPRESSION_SHOTS) {
            float f = cs2_lerpf((float)j / (float)CS2_RECOIL_SUPPRESSION_SHOTS, CS2_RECOIL_SUPPRESSION_FACTOR, 1.0f);
            fMagnitude *= f;
        }
        if (out_angle) out_angle[j] = fAngle;
        if (out_mag) out_mag[j] = fMagnitude;
    }
}

/* Valve CCSWeaponInfo::GetRecoilOffsets: index wraps mod 64; regenerates the prefix on the fly
 * (<= 64 x 2 Park-Miller draws + 40 warm-up), so no table init / upload is needed on either side. */
static inline CS2_HD void cs2_recoil_offsets(int wid, int mode, int index, float* angle, float* magnitude) {
    index = index % CS2_RECOIL_TABLE_LEN;
    if (index < 0) index += CS2_RECOIL_TABLE_LEN;
    const CS2WeaponSpec* w = cs2_weapon_spec(wid);
    float rmag, rmag_var, rang, rang_var;
    cs2_recoil_mode_params(wid, mode, &rmag, &rmag_var, &rang, &rang_var);
    CS2UniformRandomStream rs;
    cs2_urs_set_seed(&rs, w->recoil_seed);
    float fAngle = 0.0f, fMagnitude = 0.0f;
    for (int j = 0; j <= index; ++j) {
        float fAngleNew = rang + cs2_urs_float(&rs, -rang_var, +rang_var);
        float fMagnitudeNew = rmag + cs2_urs_float(&rs, -rmag_var, +rmag_var);
        if (w->full_auto && j > 0) {
            fAngle = cs2_lerpf(CS2_RECOIL_VARIANCE, fAngle, fAngleNew);
            fMagnitude = cs2_lerpf(CS2_RECOIL_VARIANCE, fMagnitude, fMagnitudeNew);
        } else {
            fAngle = fAngleNew;
            fMagnitude = fMagnitudeNew;
        }
        /* suppression scales fMagnitude in place, so it also feeds the next shot's Lerp (as in Valve) */
        if (w->full_auto && j < CS2_RECOIL_SUPPRESSION_SHOTS) {
            float f = cs2_lerpf((float)j / (float)CS2_RECOIL_SUPPRESSION_SHOTS, CS2_RECOIL_SUPPRESSION_FACTOR, 1.0f);
            fMagnitude *= f;
        }
    }
    *angle = fAngle;
    *magnitude = fMagnitude;
}

static inline CS2_HD int cs2_weapon_from_def_idx(uint16_t def_idx) {
    for (int i = 0; i < CS2_MAX_WEAPONS; ++i) {
        if (cs2_weapon_spec(i)->item_def_idx == def_idx) return i;
    }
    return CS2_WPN_KNIFE;
}
