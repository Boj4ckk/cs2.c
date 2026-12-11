#pragma once
/* Hitboxes, damage, armor, firing, wallbang, recoil, and kill economy. */
/* =========================================================================
 * Combat: hitboxes, damage, firing, recoil
 * ========================================================================= */
CS2_FN int cs2_ray_sphere(CS2V3 o, CS2V3 d, CS2V3 c, float r, float* t) {
    CS2V3 oc = v3_sub(o, c);
    float b = v3_dot(oc, d);
    float cc = v3_dot(oc, oc) - r * r;
    float disc = b * b - cc;
    if (disc < 0.0f) return 0;
    float s = sqrtf(disc);
    float t0 = -b - s;
    if (t0 < 0.0f) t0 = -b + s;
    if (t0 < 0.0f) return 0;
    *t = t0;
    return 1;
}
/* Ray (unit d) vs vertical capped cylinder. */
CS2_FN int cs2_ray_vcyl(CS2V3 o, CS2V3 d, float cx, float cy, float z0, float z1, float r, float* t_out) {
    float best = 1.0e30f;
    int hit = 0;
    float ox = o.x - cx, oy = o.y - cy;
    float a = d.x * d.x + d.y * d.y;
    if (a > 1.0e-12f) {
        float b = ox * d.x + oy * d.y;
        float c = ox * ox + oy * oy - r * r;
        float disc = b * b - a * c;
        if (disc >= 0.0f) {
            float t = (-b - sqrtf(disc)) / a;
            if (t >= 0.0f) {
                float z = o.z + t * d.z;
                if (z >= z0 && z <= z1) { best = t; hit = 1; }
            }
        }
    }
    if (fabsf(d.z) > 1.0e-12f) {
        for (int k = 0; k < 2; ++k) {
            float zc = k == 0 ? z0 : z1;
            float t = (zc - o.z) / d.z;
            if (t >= 0.0f && t < best) {
                float px = ox + t * d.x, py = oy + t * d.y;
                if (px * px + py * py <= r * r) { best = t; hit = 1; }
            }
        }
    }
    if (hit) *t_out = best;
    return hit;
}

/* Exact ray vs oriented capsule [a, b] of radius r. Returns 1 on hit with t in [0, tmax). */
CS2_FN int cs2_ray_capsule(CS2V3 o, CS2V3 d, CS2V3 a, CS2V3 b, float r, float tmax, float* t_out) {
    CS2V3 ba = v3_sub(b, a);
    CS2V3 oa = v3_sub(o, a);
    float baba = v3_dot(ba, ba);
    float best = tmax;
    int hit = 0;
    if (baba > 1.0e-6f) {
        float bard = v3_dot(ba, d);
        float baoa = v3_dot(ba, oa);
        float rdoa = v3_dot(d, oa);
        float oaoa = v3_dot(oa, oa);
        float qa = baba - bard * bard;
        float qb = baba * rdoa - baoa * bard;
        float qc = baba * oaoa - baoa * baoa - r * r * baba;
        float disc = qb * qb - qa * qc;
        if (disc >= 0.0f && qa > 1.0e-8f) {
            float t = (-qb - sqrtf(disc)) / qa;
            if (t >= 0.0f && t < best) {
                float y = baoa + t * bard;
                if (y >= 0.0f && y <= baba) { best = t; hit = 1; }
            }
        }
    }
    float ts;
    if (cs2_ray_sphere(o, d, a, r, &ts) && ts < best) { best = ts; hit = 1; }
    if (cs2_ray_sphere(o, d, b, r, &ts) && ts < best) { best = ts; hit = 1; }
    if (hit) *t_out = best;
    return hit;
}

/* Valve CS2 articulated 10-capsule skeletal hitboxes (yaw/pitch/duck/stride oriented). */
CS2_FN int cs2_ray_player(const CS2PlayerState* v, CS2V3 o, CS2V3 d, float tmax, float* t_out) {
    float px = v->pos[0], py = v->pos[1], pz = v->pos[2];
    /* Fast bounding sphere early-out */
    float dx0 = px - o.x, dy0 = py - o.y, dz0 = (pz + 36.0f) - o.z;
    float proj = dx0 * d.x + dy0 * d.y + dz0 * d.z;
    if (proj < -48.0f || proj > tmax + 48.0f) return 0;
    float s = cs2_player_height(v) * (1.0f / CS2_PLAYER_STAND_H);
    float sy, cy;
    cs2_sincosf(v->yaw * CS2_DEG2RAD, &sy, &cy);
    CS2V3 fwd = v3(cy, sy, 0.0f);
    CS2V3 right = v3(sy, -cy, 0.0f);
    float lean = cs2_clampf(v->pitch * (1.0f / 89.0f), -1.0f, 1.0f) * 2.2f;
    float stride = 0.0f, dummy_c = 0.0f;
    cs2_sincosf(v->anim_phase * (2.0f * CS2_PI_F), &stride, &dummy_c);
    float hspd2 = v->vel[0] * v->vel[0] + v->vel[1] * v->vel[1];
    float leg_swing = (hspd2 > 400.0f) ? (stride * 6.0f * s) : 0.0f;
    float duck_fwd = v->duck_amount * 4.5f;

    float best = tmax, t;
    int hg = 0;
    /* 1. Head + Neck (CS2_HG_HEAD) */
    CS2V3 head_c = v3(px + fwd.x * (lean + duck_fwd), py + fwd.y * (lean + duck_fwd), pz + cs2_eye_height(v) + 2.0f);
    if (cs2_ray_sphere(o, d, head_c, 5.2f, &t) && t < best) { best = t; hg = CS2_HG_HEAD; }
    CS2V3 neck_a = v3(px + fwd.x * duck_fwd, py + fwd.y * duck_fwd, pz + 56.0f * s);
    if (cs2_ray_capsule(o, d, neck_a, head_c, 3.4f, best, &t)) { best = t; hg = CS2_HG_HEAD; }
    /* 2. Upper & Lower Chest spine capsule (CS2_HG_CHEST) */
    CS2V3 chest_b = v3(px + fwd.x * (duck_fwd * 0.8f), py + fwd.y * (duck_fwd * 0.8f), pz + 54.0f * s);
    CS2V3 chest_a = v3(px + fwd.x * (duck_fwd * 0.4f), py + fwd.y * (duck_fwd * 0.4f), pz + 39.0f * s);
    if (cs2_ray_capsule(o, d, chest_a, chest_b, 8.2f, best, &t)) { best = t; hg = CS2_HG_CHEST; }
    /* 3. Left & Right Arm capsules (CS2_HG_CHEST / arms) */
    CS2V3 sh_r = v3(chest_b.x + right.x * 8.5f, chest_b.y + right.y * 8.5f, pz + 53.0f * s);
    CS2V3 hd_r = v3(chest_a.x + right.x * 7.5f + fwd.x * 7.0f, chest_a.y + right.y * 7.5f + fwd.y * 7.0f, pz + 43.0f * s);
    if (cs2_ray_capsule(o, d, sh_r, hd_r, 3.6f, best, &t)) { best = t; hg = CS2_HG_CHEST; }
    CS2V3 sh_l = v3(chest_b.x - right.x * 8.5f, chest_b.y - right.y * 8.5f, pz + 53.0f * s);
    CS2V3 hd_l = v3(chest_a.x - right.x * 6.0f + fwd.x * 9.0f, chest_a.y - right.y * 6.0f + fwd.y * 9.0f, pz + 44.0f * s);
    if (cs2_ray_capsule(o, d, sh_l, hd_l, 3.6f, best, &t)) { best = t; hg = CS2_HG_CHEST; }
    /* 4. Pelvis / Stomach capsule (CS2_HG_STOMACH) */
    CS2V3 pelv_a = v3(px, py, pz + 26.0f * s);
    if (cs2_ray_capsule(o, d, pelv_a, chest_a, 7.6f, best, &t)) { best = t; hg = CS2_HG_STOMACH; }
    /* 5. Left & Right Thigh + Calf capsules (CS2_HG_LEGS, stride-animated) */
    CS2V3 hip_r = v3(px + right.x * 4.8f, py + right.y * 4.8f, pz + 27.0f * s);
    CS2V3 knee_r = v3(px + right.x * 5.2f + fwd.x * (leg_swing * 0.6f + duck_fwd), py + right.y * 5.2f + fwd.y * (leg_swing * 0.6f + duck_fwd), pz + 15.0f * s);
    CS2V3 foot_r = v3(px + right.x * 5.2f + fwd.x * leg_swing, py + right.y * 5.2f + fwd.y * leg_swing, pz + 3.0f);
    if (cs2_ray_capsule(o, d, hip_r, knee_r, 4.6f, best, &t)) { best = t; hg = CS2_HG_LEGS; }
    if (cs2_ray_capsule(o, d, knee_r, foot_r, 4.0f, best, &t)) { best = t; hg = CS2_HG_LEGS; }
    CS2V3 hip_l = v3(px - right.x * 4.8f, py - right.y * 4.8f, pz + 27.0f * s);
    CS2V3 knee_l = v3(px - right.x * 5.2f - fwd.x * (leg_swing * 0.6f - duck_fwd), py - right.y * 5.2f - fwd.y * (leg_swing * 0.6f - duck_fwd), pz + 15.0f * s);
    CS2V3 foot_l = v3(px - right.x * 5.2f - fwd.x * leg_swing, py - right.y * 5.2f - fwd.y * leg_swing, pz + 3.0f);
    if (cs2_ray_capsule(o, d, hip_l, knee_l, 4.6f, best, &t)) { best = t; hg = CS2_HG_LEGS; }
    if (cs2_ray_capsule(o, d, knee_l, foot_l, 4.0f, best, &t)) { best = t; hg = CS2_HG_LEGS; }
    if (hg) *t_out = best;
    return hg;
}

/* CS2 damage: range falloff, hitgroup multiplier, armor (legs unarmored; head needs helmet). */
CS2_FN int cs2_compute_damage(const CS2WeaponSpec* w, float dist, int hitgroup, int armor, int helmet, int* armor_lost) {
    float mult = 1.0f;
    if (hitgroup == CS2_HG_HEAD) mult = w->headshot_mult;
    else if (hitgroup == CS2_HG_STOMACH) mult = 1.25f;
    else if (hitgroup == CS2_HG_LEGS) mult = 0.75f;
    float dmg = w->damage * cs2_powf(w->range_modifier, dist / 500.0f) * mult;
    *armor_lost = 0;
    int armored = armor > 0 && (hitgroup == CS2_HG_CHEST || hitgroup == CS2_HG_STOMACH ||
                                (hitgroup == CS2_HG_HEAD && helmet));
    if (armored) {
        float ratio = w->armor_ratio * 0.5f;
        float bonus = 0.5f;
        float nd = dmg * ratio;
        float taken = (dmg - nd) * bonus;
        if (taken > (float)armor) { taken = (float)armor; nd = dmg - taken / bonus; }
        dmg = nd;
        *armor_lost = (int)taken;
    }
    return (int)dmg;
}

/* Valve m_flRecoilIndex (float, +1 per shot, exponential decay when idle, 0 on reload) stored as
 * 14-bit fixed point (1/512 shot resolution, max 31.998): high 8 bits in shots_fired, low 6 bits
 * in flags bits 10..15. (int) of it is the Valve table index. */
CS2_FN float cs2_recoil_index(const CS2PlayerState* p) {
    uint32_t q = ((uint32_t)p->shots_fired << 6) | (((uint32_t)p->flags & CS2_FLI_RECOIL_MASK) >> CS2_FLI_RECOIL_SHIFT);
    return (float)q * (1.0f / 512.0f);
}
CS2_FN void cs2_set_recoil_index(CS2PlayerState* p, float v) {
    if (!(v > 0.0f)) v = 0.0f;
    if (v > 16383.0f / 512.0f) v = 16383.0f / 512.0f;
    uint32_t q = (uint32_t)(v * 512.0f);   /* exact scale by 2^9, truncation = floor for v >= 0 */
    p->shots_fired = (uint8_t)(q >> 6);
    p->flags = (uint16_t)(((uint32_t)p->flags & ~CS2_FLI_RECOIL_MASK) | ((q & 63u) << CS2_FLI_RECOIL_SHIFT));
}

/* Bot reaction counter (visible ticks) lives in nav_goal_site bits 1..7; bit 0 = assigned site. */
CS2_FN int cs2_bot_react(const CS2PlayerState* p) { return (int)(p->nav_goal_site >> 1); }
CS2_FN void cs2_bot_set_react(CS2PlayerState* p, int v) {
    if (v < 0) v = 0;
    if (v > 127) v = 127;
    p->nav_goal_site = (uint8_t)((p->nav_goal_site & 1u) | ((uint32_t)v << 1));
}

/* Camera angles shown to the player: eye + GetAimPunchAngle() * view_recoil_tracking
 * (= aim_punch * weapon_recoil_scale * 0.45). Bullets use eye + aim_punch * weapon_recoil_scale. */
CS2_FN void cs2_view_angles(const CS2PlayerState* p, float* yaw, float* pitch) {
    *yaw = p->yaw + p->aim_punch_yaw * (CS2_RECOIL_SCALE * CS2_VIEW_RECOIL_TRACKING);
    *pitch = p->pitch + p->aim_punch_pitch * (CS2_RECOIL_SCALE * CS2_VIEW_RECOIL_TRACKING);
}

/* Current total inaccuracy (radians-ish CS units) of player p. */
CS2_FN float cs2_player_inaccuracy(const CS2PlayerState* p) {
    const CS2WeaponSpec* w = cs2_weapon_spec(p->weapon_id);
    int alt = (p->scoped && (w->flags & (CS2_WPNF_ZOOM1 | CS2_WPNF_ZOOM2))) || (p->burst_mode && (w->flags & CS2_WPNF_BURST));
    float ist = alt ? w->inacc_stand_alt : w->inacc_stand;
    float icr = alt ? w->inacc_crouch_alt : w->inacc_crouch;
    float inacc = ist + (icr - ist) * p->duck_amount;
    float ms = cs2_weapon_base_max_speed(p);
    float spd = sqrtf(p->vel[0] * p->vel[0] + p->vel[1] * p->vel[1]);
    float thr = ms * CS2_DUCK_SPEED_FACTOR;
    if (spd > thr && ms > thr) inacc += w->inacc_move * fminf(1.0f, (spd - thr) / (ms - thr));
    if (p->flags & CS2_FL_ONLADDER) inacc += w->inacc_ladder;
    else if (!(p->flags & CS2_FL_ONGROUND)) inacc += w->inacc_jump;
    return inacc + p->inaccuracy;
}

/* Per-tick weapon timers: cooldown, recoil spring decay, accuracy recovery, reload. */
CS2_FN void cs2_weapon_tick(CS2PlayerState* p) {
    const CS2WeaponSpec* w = cs2_weapon_spec(p->weapon_id);
    p->fire_cooldown -= CS2_DT;
    if (p->muzzle_ttl > 0) p->muzzle_ttl--;
    if (p->hit_marker_ttl > 0) p->hit_marker_ttl--;
    /* aim punch: exp + linear decay, then velocity integration (CS:GO DecayAimPunchAngle) */
    float pp = p->aim_punch_pitch, py = p->aim_punch_yaw;
    float ef = cs2_expf(-CS2_RECOIL_DECAY_EXP * CS2_DT);
    pp = pp * ef; py = py * ef;
    float len = sqrtf(pp * pp + py * py);
    float lin = CS2_RECOIL_DECAY_LIN * CS2_DT;
    if (len > lin) { float k = 1.0f - lin / len; pp = pp * k; py = py * k; } else { pp = 0.0f; py = 0.0f; }
    pp = pp + p->aim_punch_vel_pitch * CS2_DT * 0.5f;
    py = py + p->aim_punch_vel_yaw * CS2_DT * 0.5f;
    float vf = cs2_expf(-CS2_RECOIL_VEL_DECAY * CS2_DT);
    p->aim_punch_vel_pitch = p->aim_punch_vel_pitch * vf;
    p->aim_punch_vel_yaw = p->aim_punch_vel_yaw * vf;
    p->aim_punch_pitch = pp + p->aim_punch_vel_pitch * CS2_DT * 0.5f;
    p->aim_punch_yaw = py + p->aim_punch_vel_yaw * CS2_DT * 0.5f;
    /* accuracy penalty: decays to 10% over recovery time */
    float rec = w->recovery_stand + (w->recovery_crouch - w->recovery_stand) * p->duck_amount;
    if (rec > 0.0f) p->inaccuracy = p->inaccuracy * cs2_expf(-CS2_DT * 2.302585093f / rec);
    if (p->inaccuracy < 1.0e-6f) p->inaccuracy = 0.0f;
    /* reload */
    if (p->reload_timer > 0.0f && !(p->flags & (CS2_FL_PLANTING | CS2_FL_DEFUSING))) {
        p->reload_timer -= CS2_DT;
        if (p->reload_timer <= 0.0f) {
            p->reload_timer = 0.0f;
            int need = w->max_clip - p->clip;
            int take = need < p->reserve ? need : p->reserve;
            if (take > 0) { p->clip = (int16_t)(p->clip + take); p->reserve = (int16_t)(p->reserve - take); }
            cs2_set_recoil_index(p, 0.0f);   /* AE_WPN_COMPLETE_RELOAD: m_flRecoilIndex = 0 */
        }
    }
}

CS2_FN void cs2_give_weapon(CS2PlayerState* p, int wid) {
    const CS2WeaponSpec* w = cs2_weapon_spec(wid);
    p->weapon_id = (uint8_t)wid;
    p->clip = (int16_t)w->max_clip;
    p->reserve = (int16_t)w->max_reserve;
    p->reload_timer = 0.0f;
    cs2_set_recoil_index(p, 0.0f);
    p->inaccuracy = 0.0f;
    p->scoped = 0;
}

/* Valve CCSPlayerPawn::ApplyTagging (libserver.so @ 0x15a3f00):
 * Stacking m_flFlinchStack, victim weapon maxspeed scaling, stamina penalty, and m_flVelocityModifier. */
CS2_FN void cs2_apply_tagging(CS2PlayerState* v, const CS2WeaponSpec* attacker_w, float dmg_scale) {
    float fl_base = attacker_w->flinch_large > 0.0f ? attacker_w->flinch_large : 0.50f;
    float fl_small = attacker_w->flinch_small > 0.0f ? attacker_w->flinch_small : 0.45f;
    if (v->flinch_stack <= 0.0f) v->flinch_stack = 1.0f;
    float stacked = fminf(fl_base, fl_base - (1.0f - v->flinch_stack) * fl_small);
    v->flinch_stack = fminf(v->flinch_stack, fmaxf(0.0f, stacked));

    float wpn_ms = cs2_weapon_base_max_speed(v);
    float t1 = fminf(1.0f, (wpn_ms - 80.0f) * (1.0f / 170.0f));
    float t2 = fmaxf(0.15f, (wpn_ms - 120.0f) * (1.0f / 130.0f));
    float upper = (t2 * 0.8f + 0.08f) * v->flinch_stack;
    float lower = fmaxf(0.20f, (t1 * 1.2f - 0.08f) * 0.25f);
    float final_mod = (lower > upper) ? lower : fminf(fmaxf(fl_base, 0.65f), upper);

    v->stamina = fminf(CS2_STAMINA_MAX, fmaxf(0.0f, v->stamina + (1.0f - final_mod) * 8.0f));
    float new_vm = 1.0f + (final_mod - 1.0f) * dmg_scale;
    v->vel_modifier = fminf(v->vel_modifier, new_vm);
    v->vel[0] *= final_mod;
    v->vel[1] *= final_mod;
}

/* Drop active weapon (or C4) onto the floor when a player dies. */
CS2_FN void cs2_drop_item(CS2EnvState* env, const float pos[3], uint8_t wid, int16_t clip, int16_t reserve, uint8_t is_c4) {
    int slot = -1;
    for (int k = 0; k < CS2_MAX_GROUND_ITEMS; ++k) if (!env->ground_items[k].active) { slot = k; break; }
    if (slot < 0) slot = 0;
    CS2GroundItem* gi = &env->ground_items[slot];
    gi->pos[0] = pos[0]; gi->pos[1] = pos[1]; gi->pos[2] = pos[2];
    gi->weapon_id = wid; gi->clip = clip; gi->reserve = reserve; gi->is_c4 = is_c4; gi->active = 1;
}

/* Apply damage from attacker ai to victim vi; returns hp actually removed. */
CS2_FN int cs2_apply_damage(CS2EnvState* env, int ai, int vi, int dmg, int armor_lost) {
    CS2PlayerState* v = &env->players[vi];
    CS2PlayerState* a = &env->players[ai];
    int taken = dmg < v->hp ? dmg : v->hp;
    if (taken < 0) taken = 0;
    v->hp = (int16_t)(v->hp - taken);
    int ar = (int)v->armor - armor_lost;
    v->armor = (int16_t)(ar < 0 ? 0 : ar);
    a->damage_dealt += (float)taken;
    a->hit_marker_ttl = CS2_HITMARK_TTL;
    if (v->hp <= 0) {
        v->hp = 0;
        v->alive = 0;
        v->deaths++;
        v->death_timer = CS2_DEATH_TIME;
        v->flags &= ~(CS2_FL_PLANTING | CS2_FL_DEFUSING);
        if (v->weapon_id != CS2_WPN_KNIFE && v->weapon_id != CS2_WPN_GRENADE && v->weapon_id < CS2_WPN_FLASHBANG) {
            cs2_drop_item(env, v->pos, v->weapon_id, v->clip, v->reserve, (v->weapon_id == CS2_WPN_C4) ? 1u : 0u);
        }
        if (ai != vi) {
            a->kills++;
            a->money += cs2_weapon_spec(a->weapon_id)->kill_award;
            if (a->money > 16000) a->money = 16000;
        }
    }
    return taken;
}

/* Source 2 CSurfaceData penetration modifiers: *mod scales the wall-thickness budget, *dmg_mod the damage. */
CS2_FN void cs2_surf_pen(uint32_t surf, float* mod, float* dmg_mod) {
    if (surf == CS2_SURF_GLASS)      { *mod = 0.95f; *dmg_mod = 0.90f; }
    else if (surf == CS2_SURF_WOOD)  { *mod = 0.85f; *dmg_mod = 0.82f; }
    else if (surf == CS2_SURF_METAL) { *mod = 0.50f; *dmg_mod = 0.60f; }
    else                             { *mod = 0.40f; *dmg_mod = 0.55f; }   /* concrete / default */
}

/* TraceToExit: thickness of the solid entered at hit_p along dir, or -1 if no exit within max_thick.
 * Probes q_k = hit_p + dir * 4k and casts back toward hit_p; the first surface strictly before hit_p is the
 * exit face (two-sided triangles, so a probe still inside the solid sees nothing until it reaches hit_p). */
CS2_FN float cs2_pen_exit(const CS2Map* map, CS2V3 hit_p, CS2V3 dir, float max_thick) {
    float bd[3] = { -dir.x, -dir.y, -dir.z };
    int nsteps = (int)ceilf(max_thick * (1.0f / CS2_PEN_STEP));
    for (int k = 1; k <= nsteps; ++k) {
        float s = fminf((float)k * CS2_PEN_STEP, max_thick);
        float q3[3] = { hit_p.x + dir.x * s, hit_p.y + dir.y * s, hit_p.z + dir.z * s };
        float tb, n[3];
        uint32_t sf;
        if (cs2_bullet_raycast(map, q3, bd, s - 0.05f, &tb, n, &sf) >= 0) return s - tb;
    }
    return -1.0f;
}

/* HandleBulletPenetration: trace eye -> range through up to CS2_PEN_MAX_WALLS walls. Each wall costs
 * dmg_mod * max(0.15, 1 - thick / (pen_left * mod * 24)) of the damage and 0.5 of the penetration power; the bullet
 * stops if the exit is farther than min(pen_left * 18, pen_left * mod * 24) or damage drops below 12%.
 * Returns the final impact point; *victim / *hg / *dist (total path length) / *dmg_mult describe a player hit. */
CS2_FN CS2V3 cs2_bullet_trace(const CS2EnvState* env, int si, const CS2Map* map, CS2V3 eye, CS2V3 dir,
                              float range, float penetration, float* dmg_mult, float* dist, int* victim, int* hg) {
    const CS2PlayerState* p = &env->players[si];
    CS2V3 o = eye;
    float traveled = 0.0f, mult = 1.0f, pen_left = penetration;
    float d3[3] = { dir.x, dir.y, dir.z };
    *victim = -1; *hg = 0; *dmg_mult = 1.0f; *dist = range;
    for (int pen = 0; pen <= CS2_PEN_MAX_WALLS; ++pen) {
        float left = range - traveled;
        float o3[3] = { o.x, o.y, o.z };
        float tw = left, t_hit, nrm[3];
        uint32_t surf = 0;
        int hit_wall = left > 0.0f && cs2_bullet_raycast(map, o3, d3, left, &t_hit, nrm, &surf) >= 0;
        if (hit_wall) tw = t_hit;
        float best = tw;
        for (int j = 0; j < env->num_players; ++j) {
            if (j == si) continue;
            const CS2PlayerState* v = &env->players[j];
            if (!v->alive || v->team == p->team) continue;
            float t;
            int g = cs2_ray_player(v, o, dir, best, &t);
            if (g && t < best) { best = t; *victim = j; *hg = g; }
        }
        CS2V3 end = v3_add(o, v3_scale(dir, best));
        if (*victim >= 0 || !hit_wall || pen == CS2_PEN_MAX_WALLS) {
            *dmg_mult = mult; *dist = traveled + best;
            return end;
        }
        float mod, dm;
        cs2_surf_pen(surf, &mod, &dm);
        float lim = pen_left * mod * 24.0f;
        float thick = pen_left > 0.0f ? cs2_pen_exit(map, end, dir, fminf(pen_left * 18.0f, lim)) : -1.0f;
        if (thick < 0.0f) return end;
        mult = mult * dm * fmaxf(0.15f, 1.0f - thick / (lim + 1.0e-3f));
        if (mult < CS2_PEN_MIN_MULT) return end;
        o = v3_add(end, v3_scale(dir, thick + 0.5f));
        traveled = traveled + tw + thick + 0.5f;
        pen_left = pen_left - 0.5f;
    }
    return o;
}

CS2_FN void cs2_add_smoke_hole(CS2EnvState* env, CS2V3 p0, CS2V3 p1, float radius, float ttl);
CS2_FN float cs2_pt_seg_dist2(CS2V3 q, CS2V3 p0, CS2V3 p1);

/* Fire one shot (caller has checked cooldown/ammo). Returns victim index or -1. */
CS2_FN int cs2_player_fire(CS2EnvState* env, int si, const CS2Map* map) {
    CS2PlayerState* p = &env->players[si];
    const CS2WeaponSpec* w = cs2_weapon_spec(p->weapon_id);
    uint32_t* rng = &env->rng_state;
    CS2V3 eye = v3(p->pos[0], p->pos[1], p->pos[2] + cs2_eye_height(p));

    float inacc = cs2_player_inaccuracy(p);
    int alt_mode = (p->scoped && (w->flags & (CS2_WPNF_ZOOM1 | CS2_WPNF_ZOOM2))) || (p->burst_mode && (w->flags & CS2_WPNF_BURST));
    float eff_spread = alt_mode ? w->spread_alt : w->spread;
    int nb = w->num_bullets > 0 ? (int)w->num_bullets : 1;
    CS2V3 f, r, u;
    cs2_angle_vectors(p->yaw + p->aim_punch_yaw * CS2_RECOIL_SCALE,
                      p->pitch + p->aim_punch_pitch * CS2_RECOIL_SCALE, &f, &r, &u);
    float pen_power = (w->flags & (CS2_WPNF_MELEE | CS2_WPNF_TASER)) ? 0.0f : w->penetration;
    int any_victim = -1;
    CS2V3 endp = eye;
    for (int pel = 0; pel < nb; ++pel) {
        float r0 = cs2_rng_f32(rng), a0 = cs2_rng_f32(rng) * (2.0f * CS2_PI_F);
        float r1 = cs2_rng_f32(rng), a1 = cs2_rng_f32(rng) * (2.0f * CS2_PI_F);
        float s0, c0, s1, c1;
        cs2_sincosf(a0, &s0, &c0);
        cs2_sincosf(a1, &s1, &c1);
        float sx = c0 * r0 * inacc + c1 * r1 * eff_spread;
        float sy = s0 * r0 * inacc + s1 * r1 * eff_spread;
        CS2V3 dir = v3_norm(v3_add(f, v3_add(v3_scale(r, sx), v3_scale(u, sy))));

        float dmg_mult = 1.0f, dist = 0.0f;
        int victim = -1, hg = 0;
        endp = cs2_bullet_trace(env, si, map, eye, dir, w->range, pen_power, &dmg_mult, &dist, &victim, &hg);
        /* Check ray against active dynamic map entities (breakable vents/glass & rotating doors) */
        if (env->num_dyn_ents > 0) {
            float best_dt = dist;
            int hit_de = -1;
            for (int k = 0; k < (int)env->num_dyn_ents && k < CS2_MAX_DYN_ENTS; ++k) {
                float td;
                if (cs2_ray_dyn_ent(&env->dyn_ents[k], eye, dir, best_dt, &td)) { best_dt = td; hit_de = k; }
            }
            if (hit_de >= 0) {
                CS2DynEntity* de = &env->dyn_ents[hit_de];
                if (de->type == CS2_DYN_BREAKABLE) {
                    de->hp -= w->damage;
                    if (de->hp <= 0.0f) { de->hp = 0.0f; de->broken = 1u; }
                } else {
                    /* Solid closed door stops bullet before victim */
                    victim = -1;
                    endp = v3_add(eye, v3_scale(dir, best_dt));
                }
            }
        }

        /* CS2 bullet smoke carving: bullets piercing an active smoke cloud carve a 22 in tunnel for 0.35 s */
        if (pel == 0 && !(w->flags & CS2_WPNF_MELEE)) {
            for (int sc = 0; sc < CS2_MAX_SMOKES; ++sc) {
                if (!env->smokes[sc].active) continue;
                if (cs2_pt_seg_dist2(v3_ld(env->smokes[sc].pos), eye, endp) <= CS2_SMOKE_RADIUS * CS2_SMOKE_RADIUS) {
                    cs2_add_smoke_hole(env, eye, endp, 22.0f, 0.35f);
                    break;
                }
            }
        }

        if (victim >= 0) {
            any_victim = victim;
            CS2PlayerState* v = &env->players[victim];
            CS2WeaponSpec ws = *w;
            ws.damage = ws.damage * dmg_mult;
            int al;
            int dmg = cs2_compute_damage(&ws, dist, hg, v->armor, v->has_helmet, &al);
            if (dmg < 1) dmg = 1;
            cs2_apply_damage(env, si, victim, dmg, al);
            /* Exact Valve CCSPlayerPawn::ApplyTagging (libserver.so @ 0x15a3f00) */
            cs2_apply_tagging(v, w, 1.0f);
        }
    }

    v3_st(env->tracer_start, eye);
    v3_st(env->tracer_end, endp);
    env->tracer_ttl = CS2_TRACER_TTL;
    p->muzzle_ttl = CS2_MUZZLE_TTL;

    p->inaccuracy += alt_mode ? w->inacc_fire_alt : w->inacc_fire;
    float ridx = cs2_recoil_index(p);
    if (w->recoil_mag > 0.0f) {
        int mode = alt_mode ? 1 : 0;
        int idx = w->full_auto ? (int)ridx : (int)(cs2_rng_u32(rng) & (CS2_RECOIL_TABLE_LEN - 1));
        float ang, mag;
        cs2_recoil_offsets(p->weapon_id, mode, idx, &ang, &mag);
        float sa, ca;
        cs2_sincosf(ang * CS2_DEG2RAD, &sa, &ca);
        float kick_yaw = -sa * mag, kick_pitch = -ca * mag;
        p->aim_punch_vel_yaw = kick_yaw + p->aim_punch_vel_yaw;
        p->aim_punch_vel_pitch = kick_pitch + p->aim_punch_vel_pitch;
    }
    cs2_set_recoil_index(p, ridx + 1.0f);
    if (!(w->flags & CS2_WPNF_MELEE)) p->clip--;
    p->fire_cooldown += alt_mode ? w->cycle_time_alt : w->cycle_time;
    if (w->flags & CS2_WPNF_UNZOOM_ON_SHOT) p->scoped = 0;
    return any_victim;
}

