#!/usr/bin/env python3
"""Genera data/scenarios.json usando el codificador de features original.

Cada escenario se describe como un BattleState plausible de Gen 1 y se pasa por
encode_battle_state() del repo PokeBench, de modo que el vector de 351 números
es exactamente del tipo que la red vio al entrenar. Los metadatos legibles
(nombres, explicaciones en español) se escriben a mano para principiantes.

Uso:
    POKEBENCH_SRC=/ruta/a/PokeBench/src python tools/make_scenarios.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Estadísticas base Gen 1 (ataque especial = defensa especial en esa generación).
SPECIES = {
    "Charizard": dict(types=["Fuego", "Volador"], hp=78, atk=84, dfn=78, spc=85, spe=100),
    "Venusaur": dict(types=["Planta", "Veneno"], hp=80, atk=82, dfn=83, spc=100, spe=80),
    "Blastoise": dict(types=["Agua"], hp=79, atk=83, dfn=100, spc=85, spe=78),
    "Raichu": dict(types=["Eléctrico"], hp=60, atk=90, dfn=55, spc=90, spe=100),
    "Snorlax": dict(types=["Normal"], hp=160, atk=110, dfn=65, spc=65, spe=30),
    "Alakazam": dict(types=["Psíquico"], hp=55, atk=50, dfn=45, spc=135, spe=120),
    "Golem": dict(types=["Roca", "Tierra"], hp=80, atk=110, dfn=130, spc=55, spe=45),
    "Tauros": dict(types=["Normal"], hp=75, atk=100, dfn=95, spc=70, spe=110),
    "Gengar": dict(types=["Fantasma", "Veneno"], hp=60, atk=65, dfn=60, spc=130, spe=110),
    "Starmie": dict(types=["Agua", "Psíquico"], hp=60, atk=75, dfn=85, spc=100, spe=115),
    "Exeggutor": dict(types=["Planta", "Psíquico"], hp=95, atk=95, dfn=85, spc=125, spe=55),
    "Chansey": dict(types=["Normal"], hp=250, atk=5, dfn=5, spc=105, spe=50),
    "Jolteon": dict(types=["Eléctrico"], hp=65, atk=65, dfn=60, spc=110, spe=130),
    "Lapras": dict(types=["Agua", "Hielo"], hp=130, atk=85, dfn=80, spc=95, spe=60),
    "Rhydon": dict(types=["Tierra", "Roca"], hp=105, atk=130, dfn=120, spc=45, spe=40),
    "Slowbro": dict(types=["Agua", "Psíquico"], hp=95, atk=75, dfn=110, spc=80, spe=30),
    "Dragonite": dict(types=["Dragón", "Volador"], hp=91, atk=134, dfn=95, spc=100, spe=80),
    "Cloyster": dict(types=["Agua", "Hielo"], hp=50, atk=95, dfn=180, spc=85, spe=70),
    "Zapdos": dict(types=["Eléctrico", "Volador"], hp=90, atk=90, dfn=85, spc=125, spe=100),
    "Articuno": dict(types=["Hielo", "Volador"], hp=90, atk=85, dfn=100, spc=125, spe=85),
}


def active(name, hp, status=None, off=1.0, dfn=1.0, boosts=None, **kw):
    from poke_harness.core.state import ActivePokemonState

    s = SPECIES[name]
    return ActivePokemonState(
        species=name.lower(), hp_fraction=hp, types=[t.lower() for t in s["types"]],
        status=status, boosts=boosts or {}, base_speed=s["spe"], base_hp=s["hp"],
        base_atk=s["atk"], base_def=s["dfn"], base_spa=s["spc"], base_spd=s["spc"],
        level=80, offensive_multiplier=off, defensive_multiplier=dfn, **kw,
    )


def move(mid, mtype, category, power, acc, mult, stab, dmg, **kw):
    from poke_harness.core.state import MoveInfo

    return MoveInfo(
        id=mid, type=mtype, category=category, base_power=power, accuracy=acc,
        type_multiplier=mult, is_stab=stab, expected_damage=dmg,
        accuracy_weighted_damage=dmg * (acc if acc <= 1 else acc / 100.0),
        kills_opponent=kw.pop("kills", False), **kw,
    )


def bench(name, hp, off=1.0, dfn=1.0, status=None, fainted=False, **kw):
    from poke_harness.core.state import BenchPokemonState

    s = SPECIES[name]
    return BenchPokemonState(
        species=name.lower(), hp_fraction=0.0 if fainted else hp,
        types=[t.lower() for t in s["types"]], status=status, fainted=fainted,
        offensive_multiplier=off, defensive_multiplier=dfn,
        can_switch=not fainted, bench_outspeeds=kw.pop("outspeeds", 0.5),
        is_paralyzed=status == "PAR", is_incapacitated=status in ("SLP", "FRZ"),
        is_burned_or_poisoned=status in ("BRN", "PSN"), **kw,
    )


def opp_bench(name, hp, off=1.0, dfn=1.0, status=None, **kw):
    from poke_harness.core.state import OpponentBenchPokemonState

    s = SPECIES[name]
    return OpponentBenchPokemonState(
        species=name.lower(), hp_fraction=hp, is_fainted=False,
        is_paralyzed=status == "PAR", is_incapacitated=status in ("SLP", "FRZ"),
        level=80, base_speed=s["spe"], base_hp=s["hp"],
        offensive_vs_my_active=off, defensive_vs_my_active=dfn, **kw,
    )


def history(*turns):
    from poke_harness.core.state import HistoryTurnState

    return [HistoryTurnState(**t) for t in turns]


def act(kind, label, detail, explanation, legal=True):
    return dict(kind=kind, label=label, detail=detail, explanation=explanation, legal=legal)


def switch_action(name, hp, note, legal=True):
    return act("switch", f"Cambiar a {name}", f"Banquillo · vida {round(hp * 100)} %", note, legal)


def build_scenarios():
    from poke_harness.core.state import BattleState

    scenarios = []

    # 1 · Ventaja clara -------------------------------------------------------
    scenarios.append(dict(
        id="ventaja-clara", tab="Ventaja clara",
        title="Ventaja clara: fuego contra planta",
        subtitle="Charizard (tuyo) frente a Venusaur (rival)",
        explanation=(
            "En Pokémon, cada tipo es fuerte o débil contra otros, como piedra-papel-tijera. "
            "El fuego quema a la planta: los ataques de fuego de Charizard hacen el doble de daño "
            "a Venusaur, y Charizard además es más rápido, así que golpea primero. "
            "La pregunta para la red es qué movimiento de fuego conviene: el seguro o el potente "
            "que a veces falla."
        ),
        state=BattleState(
            turn=9,
            my_active=active("Charizard", 0.82, off=2.0, dfn=0.5),
            opponent_active=active("Venusaur", 0.64, off=0.5, dfn=2.0,
                                   prob_sleep=0.55, prob_para=0.05, prob_recovery=0.2,
                                   expected_unrevealed_max_dmg=0.22),
            my_moves=[
                move("flamethrower", "fire", "special", 95, 1.0, 2.0, True, 0.58),
                move("fireblast", "fire", "special", 120, 0.85, 2.0, True, 0.74, kills=True),
                move("slash", "normal", "physical", 70, 1.0, 1.0, False, 0.24),
                move("swordsdance", "normal", "status", 0, 1.0, 1.0, False, 0.0, is_self_boost=True),
            ],
            my_bench=[
                bench("Blastoise", 1.0, off=0.5, dfn=0.5, outspeeds=0.0,
                      opp_expected_damage_vs_bench=0.18, bench_max_expected_damage_vs_opp=0.22),
                bench("Raichu", 0.91, off=1.0, dfn=1.0, outspeeds=1.0,
                      opp_expected_damage_vs_bench=0.3, bench_max_expected_damage_vs_opp=0.28),
                bench("Snorlax", 0.77, off=1.0, dfn=1.0, outspeeds=0.0,
                      opp_expected_damage_vs_bench=0.2, bench_max_expected_damage_vs_opp=0.3),
                bench("Alakazam", 1.0, off=1.0, dfn=1.0, outspeeds=1.0,
                      opp_expected_damage_vs_bench=0.26, bench_max_expected_damage_vs_opp=0.42),
                bench("Golem", 0.68, off=1.0, dfn=0.5, outspeeds=0.0,
                      opp_expected_damage_vs_bench=0.34, bench_max_expected_damage_vs_opp=0.3),
            ],
            opponent_remaining_pokemon=5, force_switch=False, outspeeds=1.0,
            opp_unrevealed_count=3, opp_max_expected_damage=0.22, opp_can_ko_me=False,
            opp_has_revealed_status=True,
            opponent_bench=[opp_bench("Starmie", 0.88, off=2.0, dfn=0.5),
                            opp_bench("Tauros", 1.0, off=1.0, dfn=1.0)],
            history=history(dict(my_dmg_dealt_frac=0.36, opp_dmg_dealt_frac=0.18),
                            dict(my_was_switch=1.0, opp_dmg_dealt_frac=0.0)),
        ),
        actions=[
            act("move", "Lanzallamas", "Fuego · daño seguro ≈58 % de su vida",
                "Golpe de fuego fiable: no falla y deja a Venusaur muy tocado."),
            act("move", "Llamarada", "Fuego · más daño (≈74 %) pero falla el 15 % de las veces",
                "El golpe fuerte: si acierta, Venusaur cae; si falla, le regalas un turno."),
            act("move", "Cuchillada", "Normal · daño modesto ≈24 %",
                "Ataque neutro, sin ventaja de tipo: peor que el fuego aquí."),
            act("move", "Danza Espada", "Sube tu ataque; no hace daño este turno",
                "Prepararse para después, aunque ya vas ganando el duelo."),
            switch_action("Blastoise", 1.0, "Cambiar regala un turno sin atacar; no hace falta yendo en ventaja."),
            switch_action("Raichu", 0.91, "Cambiar regala un turno sin atacar; no hace falta yendo en ventaja."),
            switch_action("Snorlax", 0.77, "Cambiar regala un turno sin atacar; no hace falta yendo en ventaja."),
            switch_action("Alakazam", 1.0, "Cambiar regala un turno sin atacar; no hace falta yendo en ventaja."),
            switch_action("Golem", 0.68, "Cambiar regala un turno sin atacar; no hace falta yendo en ventaja."),
        ],
    ))

    # 2 · Peligro de KO ------------------------------------------------------
    scenarios.append(dict(
        id="peligro-ko", tab="Peligro de caer",
        title="Peligro de caer: tu Alakazam está a 28 % de vida",
        subtitle="Alakazam (tuyo, frágil y rapidísimo) frente a Tauros (rival, casi entero)",
        explanation=(
            "Alakazam es un cañón de cristal: pega muy fuerte y es de los más rápidos, pero aguanta "
            "poco. Tauros está casi entero y su próximo golpe probablemente lo tumbe. Alakazam se mueve "
            "antes, así que la red debe decidir: curarse, paralizar a Tauros para frenarlo, atacar "
            "aunque no lo tumbe, o cambiar a un compañero que aguante el golpe. "
            "Ojo: uno de tu banquillo ya cayó y no puede salir (acción ilegal, probabilidad 0)."
        ),
        state=BattleState(
            turn=17,
            my_active=active("Alakazam", 0.28, off=1.0, dfn=1.0),
            opponent_active=active("Tauros", 0.91, off=1.0, dfn=1.0,
                                   prob_para=0.1, prob_recovery=0.0, prob_explosion=0.05,
                                   expected_unrevealed_max_dmg=0.45),
            my_moves=[
                move("psychic", "psychic", "special", 90, 1.0, 1.0, True, 0.44),
                move("recover", "normal", "status", 0, 1.0, 1.0, False, 0.0,
                     is_heal=True, heal_net_gain=0.5),
                move("thunderwave", "electric", "status", 0, 1.0, 1.0, False, 0.0,
                     inflicts_paralyze=True),
                move("seismictoss", "fighting", "physical", 0, 1.0, 1.0, False, 0.23),
            ],
            my_bench=[
                bench("Snorlax", 0.84, off=1.0, dfn=1.0, outspeeds=0.0,
                      opp_expected_damage_vs_bench=0.3, bench_max_expected_damage_vs_opp=0.34,
                      bench_is_safe_pivot=True),
                bench("Golem", 0.72, off=1.0, dfn=0.5, outspeeds=0.0,
                      opp_expected_damage_vs_bench=0.2, bench_max_expected_damage_vs_opp=0.3,
                      bench_is_safe_pivot=True),
                bench("Starmie", 0.95, off=1.0, dfn=1.0, outspeeds=1.0,
                      opp_expected_damage_vs_bench=0.36, bench_max_expected_damage_vs_opp=0.3),
                bench("Exeggutor", 0.6, off=1.0, dfn=1.0, outspeeds=0.0,
                      opp_expected_damage_vs_bench=0.32, bench_max_expected_damage_vs_opp=0.38),
                bench("Raichu", 0.0, fainted=True),
            ],
            opponent_remaining_pokemon=4, force_switch=False, outspeeds=1.0,
            opp_unrevealed_count=2, opp_max_expected_damage=0.45, opp_can_ko_me=True,
            opponent_bench=[opp_bench("Chansey", 0.79, off=0.5, dfn=1.0),
                            opp_bench("Zapdos", 1.0, off=1.0, dfn=1.0)],
            history=history(dict(my_dmg_dealt_frac=0.09, opp_dmg_dealt_frac=0.41),
                            dict(my_used_status=1.0, opp_dmg_dealt_frac=0.31)),
        ),
        actions=[
            act("move", "Psíquico", "Psíquico · daño ≈44 % de su vida",
                "Atacar fuerte antes de caer: no lo tumba, pero lo deja a media vida."),
            act("move", "Recuperación", "Te cura el 50 % de tu vida",
                "Curarte para aguantar el golpe… si el golpe no supera lo curado."),
            act("move", "Onda Trueno", "Paraliza: el rival se vuelve lento y a veces no se mueve",
                "Frenar a Tauros para el resto de la partida, aunque Alakazam caiga."),
            act("move", "Movimiento Sísmico", "Daño fijo ≈23 %",
                "Golpe menor y predecible: peor que Psíquico aquí."),
            switch_action("Snorlax", 0.84, "Sacar al tanque: aguanta el golpe y guarda a Alakazam para luego."),
            switch_action("Golem", 0.72, "Su coraza de roca reduce el daño físico de Tauros."),
            switch_action("Starmie", 0.95, "Rápido y entero, pero también frágil ante Tauros."),
            switch_action("Exeggutor", 0.6, "Aguanta algo y amenaza con dormir, pero entra recibiendo el golpe."),
            switch_action("Raichu", 0.0, "Ya cayó en combate: no puede volver a salir.", legal=False),
        ],
    ))

    # 3 · Rival dormido ------------------------------------------------------
    scenarios.append(dict(
        id="rival-dormido", tab="Rival dormido",
        title="Rival dormido: turnos gratis, ¿cómo aprovecharlos?",
        subtitle="Gengar (tuyo) frente a Snorlax dormido (rival)",
        explanation=(
            "Snorlax está dormido: durante unos turnos no puede atacar, pero despertará en cualquier "
            "momento. Gengar tiene un movimiento que solo funciona contra rivales dormidos y le roba "
            "vida (Come Sueños), otro eléctrico fiable y una opción extrema: explotar, haciendo un "
            "daño enorme a cambio de caer él también. Además hay una regla: no puedes dormir a un "
            "segundo rival mientras uno ya duerme, así que Hipnosis no serviría ahora."
        ),
        state=BattleState(
            turn=12,
            my_active=active("Gengar", 0.76, off=1.0, dfn=1.0),
            opponent_active=active("Snorlax", 0.88, status="SLP", off=1.0, dfn=1.0,
                                   prob_recovery=0.45, prob_explosion=0.15,
                                   expected_unrevealed_max_dmg=0.5),
            my_moves=[
                move("dreameater", "psychic", "special", 100, 1.0, 1.0, False, 0.42,
                     is_heal=True, heal_net_gain=0.21),
                move("thunderbolt", "electric", "special", 95, 1.0, 1.0, False, 0.3),
                move("explosion", "normal", "physical", 170, 1.0, 1.0, False, 0.83,
                     is_self_ko=True),
                move("hypnosis", "psychic", "status", 0, 0.6, 1.0, False, 0.0,
                     inflicts_sleep=True, status_move_blocked=True),
            ],
            my_bench=[
                bench("Tauros", 1.0, off=1.0, dfn=1.0, outspeeds=1.0,
                      opp_expected_damage_vs_bench=0.34, bench_max_expected_damage_vs_opp=0.4),
                bench("Lapras", 0.9, off=1.0, dfn=1.0, outspeeds=1.0,
                      opp_expected_damage_vs_bench=0.28, bench_max_expected_damage_vs_opp=0.36),
                bench("Jolteon", 0.83, off=1.0, dfn=1.0, outspeeds=1.0,
                      opp_expected_damage_vs_bench=0.4, bench_max_expected_damage_vs_opp=0.3),
                bench("Slowbro", 1.0, off=1.0, dfn=1.0, outspeeds=0.0,
                      opp_expected_damage_vs_bench=0.26, bench_max_expected_damage_vs_opp=0.28),
                bench("Charizard", 0.55, off=1.0, dfn=1.0, outspeeds=1.0,
                      opp_expected_damage_vs_bench=0.44, bench_max_expected_damage_vs_opp=0.32),
            ],
            opponent_remaining_pokemon=5, force_switch=False, outspeeds=1.0,
            opponent_has_sleep=True, opp_unrevealed_count=4,
            opp_max_expected_damage=0.5, opp_can_ko_me=False, opp_sleep_turns_norm=0.4,
            opponent_bench=[opp_bench("Alakazam", 1.0, off=2.0, dfn=1.0)],
            history=history(dict(my_used_status=1.0, status_inflicted_event=1.0),
                            dict(my_dmg_dealt_frac=0.12, opp_used_recovery=1.0)),
        ),
        actions=[
            act("move", "Come Sueños", "Solo contra dormidos · daño ≈42 % y te curas la mitad",
                "Aprovechar el sueño: daño grande y además recuperas vida."),
            act("move", "Rayo", "Eléctrico · daño ≈30 %",
                "Golpe fiable, pero desperdicia la oportunidad especial del sueño."),
            act("move", "Explosión", "Daño ≈83 %, pero Gengar cae también",
                "Intercambiar tu Pokémon por casi todo Snorlax: drástico y quizá innecesario."),
            act("move", "Hipnosis", "Dormir al rival… pero ya hay uno dormido",
                "La regla de sueño lo impide: sería un turno perdido."),
            switch_action("Tauros", 1.0, "Cambiar durante el sueño es seguro, pero pierdes el turno gratis de Gengar."),
            switch_action("Lapras", 0.9, "Cambiar durante el sueño es seguro, pero pierdes el turno gratis de Gengar."),
            switch_action("Jolteon", 0.83, "Cambiar durante el sueño es seguro, pero pierdes el turno gratis de Gengar."),
            switch_action("Slowbro", 1.0, "Cambiar durante el sueño es seguro, pero pierdes el turno gratis de Gengar."),
            switch_action("Charizard", 0.55, "Cambiar durante el sueño es seguro, pero pierdes el turno gratis de Gengar."),
        ],
    ))

    # 4 · Decisión de cambio -------------------------------------------------
    scenarios.append(dict(
        id="decision-cambio", tab="¿Cambiar o aguantar?",
        title="¿Cambiar o aguantar? Tu Rhydon teme al agua",
        subtitle="Rhydon (tuyo, tierra/roca) frente a Starmie (rival, agua/psíquico)",
        explanation=(
            "El agua es el peor enemigo de la tierra y la roca: los ataques de agua de Starmie hacen "
            "cuádruple daño a Rhydon y Starmie es mucho más rápida, así que golpea primero y puede "
            "tumbarlo de un golpe. Rhydon pega fortísimo si sobrevive… pero probablemente no sobreviva. "
            "En el banquillo tienes compañeros que aguantan el agua mucho mejor. "
            "Cambiar también tiene coste: quien entre recibirá el golpe de este turno."
        ),
        state=BattleState(
            turn=6,
            my_active=active("Rhydon", 0.69, off=1.0, dfn=4.0),
            opponent_active=active("Starmie", 0.95, off=4.0, dfn=1.0,
                                   prob_para=0.25, prob_recovery=0.5,
                                   expected_unrevealed_max_dmg=0.78),
            my_moves=[
                move("earthquake", "ground", "physical", 100, 1.0, 1.0, True, 0.62),
                move("rockslide", "rock", "physical", 75, 0.9, 1.0, True, 0.47),
                move("bodyslam", "normal", "physical", 85, 1.0, 1.0, False, 0.4,
                     inflicts_paralyze=True),
                move("substitute", "normal", "status", 0, 1.0, 1.0, False, 0.0),
            ],
            my_bench=[
                bench("Chansey", 0.92, off=0.5, dfn=0.5, outspeeds=0.0,
                      opp_expected_damage_vs_bench=0.14, bench_max_expected_damage_vs_opp=0.18,
                      bench_is_safe_pivot=True),
                bench("Exeggutor", 0.88, off=2.0, dfn=0.5, outspeeds=0.0,
                      opp_expected_damage_vs_bench=0.2, bench_max_expected_damage_vs_opp=0.55,
                      bench_is_safe_pivot=True),
                bench("Jolteon", 1.0, off=2.0, dfn=1.0, outspeeds=1.0,
                      opp_expected_damage_vs_bench=0.38, bench_max_expected_damage_vs_opp=0.58),
                bench("Snorlax", 0.8, off=1.0, dfn=1.0, outspeeds=0.0,
                      opp_expected_damage_vs_bench=0.24, bench_max_expected_damage_vs_opp=0.36),
                bench("Lapras", 0.74, off=1.0, dfn=0.5, outspeeds=0.0,
                      opp_expected_damage_vs_bench=0.16, bench_max_expected_damage_vs_opp=0.3),
            ],
            opponent_remaining_pokemon=6, force_switch=False, outspeeds=0.0,
            opp_unrevealed_count=5, opp_max_expected_damage=0.78, opp_can_ko_me=True,
            opp_has_revealed_recovery=True,
            opponent_bench=[opp_bench("Tauros", 1.0, off=1.0, dfn=1.0)],
            history=history(dict(my_dmg_dealt_frac=0.31, opp_dmg_dealt_frac=0.0),
                            dict(opp_was_switch=1.0)),
        ),
        actions=[
            act("move", "Terremoto", "Tierra · daño ≈62 % si llegas a atacar",
                "El golpe fuerte de Rhydon… si Starmie no lo tumba antes, que es lo probable."),
            act("move", "Avalancha", "Roca · daño ≈47 %, a veces falla",
                "Mismo problema: probablemente no llegue a usarlo."),
            act("move", "Golpe Cuerpo", "Normal · daño ≈40 % y puede paralizar",
                "Mismo problema: probablemente no llegue a usarlo."),
            act("move", "Sustituto", "Crea un muñeco que recibe golpes por ti",
                "No da tiempo: Starmie golpea primero."),
            switch_action("Chansey", 0.92, "La muralla especial: el agua apenas le hace cosquillas."),
            switch_action("Exeggutor", 0.88, "Planta contra agua: aguanta y amenaza con daño y sueño."),
            switch_action("Jolteon", 1.0, "Eléctrico contra agua y más rápido, pero frágil al entrar."),
            switch_action("Snorlax", 0.8, "Tanque general: aguanta el golpe sin problema."),
            switch_action("Lapras", 0.74, "Agua/hielo: resiste el agua rival."),
        ],
    ))

    # 5 · Rival paralizado ---------------------------------------------------
    scenarios.append(dict(
        id="rival-paralizado", tab="Rival paralizado",
        title="Rival paralizado: ahora eres tú quien manda en velocidad",
        subtitle="Jolteon (tuyo) frente a Dragonite paralizado (rival)",
        explanation=(
            "Dragonite es un dragón temible, pero está paralizado: su velocidad se reduce a la cuarta "
            "parte y cada turno tiene un 25 % de probabilidad de quedarse sin moverse. Tu Jolteon es "
            "rapidísimo y su electricidad hace daño normal al dragón (el tipo volador lo compensa). "
            "La red puede atacar sin miedo, intentar bajarle más la velocidad o guardar a Jolteon "
            "para otro rival."
        ),
        state=BattleState(
            turn=21,
            my_active=active("Jolteon", 0.67, off=1.0, dfn=1.0),
            opponent_active=active("Dragonite", 0.58, status="PAR", off=1.0, dfn=1.0,
                                   prob_para=0.2, prob_setup=0.3,
                                   expected_unrevealed_max_dmg=0.52),
            my_moves=[
                move("thunderbolt", "electric", "special", 95, 1.0, 1.0, True, 0.39),
                move("pinmissile", "bug", "physical", 14, 0.85, 1.0, False, 0.16),
                move("doublekick", "fighting", "physical", 30, 1.0, 0.5, False, 0.1),
                move("agility", "psychic", "status", 0, 1.0, 1.0, False, 0.0, is_self_boost=True),
            ],
            my_bench=[
                bench("Cloyster", 0.85, off=4.0, dfn=1.0, outspeeds=1.0,
                      opp_expected_damage_vs_bench=0.3, bench_max_expected_damage_vs_opp=0.85),
                bench("Articuno", 0.93, off=4.0, dfn=1.0, outspeeds=1.0,
                      opp_expected_damage_vs_bench=0.36, bench_max_expected_damage_vs_opp=0.8),
                bench("Snorlax", 0.71, off=1.0, dfn=1.0, outspeeds=0.0,
                      opp_expected_damage_vs_bench=0.34, bench_max_expected_damage_vs_opp=0.38),
                bench("Alakazam", 0.88, off=1.0, dfn=1.0, outspeeds=1.0,
                      opp_expected_damage_vs_bench=0.48, bench_max_expected_damage_vs_opp=0.4),
                bench("Golem", 0.64, off=2.0, dfn=0.5, outspeeds=0.0,
                      opp_expected_damage_vs_bench=0.28, bench_max_expected_damage_vs_opp=0.5),
            ],
            opponent_remaining_pokemon=3, force_switch=False, outspeeds=1.0,
            opp_unrevealed_count=1, opp_max_expected_damage=0.52, opp_can_ko_me=False,
            opponent_bench=[opp_bench("Chansey", 0.66, off=0.5, dfn=1.0),
                            opp_bench("Tauros", 0.44, status="PAR", off=1.0, dfn=1.0)],
            history=history(dict(my_used_status=1.0, status_inflicted_event=1.0,
                                 opp_dmg_dealt_frac=0.33),
                            dict(my_dmg_dealt_frac=0.42, opp_dmg_dealt_frac=0.0)),
        ),
        actions=[
            act("move", "Rayo", "Eléctrico · daño ≈39 % de su vida",
                "Atacar con ventaja de velocidad y sin miedo a que te adelante."),
            act("move", "Pin Misil", "Bicho · daño pequeño ≈16 %",
                "Golpe débil: hay opciones mejores."),
            act("move", "Doble Patada", "Lucha · daño ≈10 % (el volador lo resiste)",
                "Casi no le hace nada a un dragón volador."),
            act("move", "Agilidad", "Sube tu velocidad; ya eres el más rápido",
                "Prepararse sin necesidad: ya mandas en velocidad."),
            switch_action("Cloyster", 0.85, "El hielo hace cuádruple daño al dragón: podría rematarlo."),
            switch_action("Articuno", 0.93, "El hielo hace cuádruple daño al dragón: podría rematarlo."),
            switch_action("Snorlax", 0.71, "Aguanta bien, pero no amenaza especialmente al dragón."),
            switch_action("Alakazam", 0.88, "Rápido y fuerte, pero frágil si Dragonite se mueve."),
            switch_action("Golem", 0.64, "La roca castiga al volador y aguanta el golpe físico."),
        ],
    ))

    return scenarios


STATUS_ES = {"SLP": "Dormido", "PAR": "Paralizado", "BRN": "Quemado", "PSN": "Envenenado", "FRZ": "Congelado"}


def mon_meta(state_mon):
    name = state_mon.species.capitalize()
    return dict(
        name=name,
        types=SPECIES[name]["types"],
        hp=round(float(state_mon.hp_fraction), 4),
        status=STATUS_ES.get(state_mon.status) if state_mon.status else None,
    )


def main() -> int:
    src = os.environ.get("POKEBENCH_SRC")
    if not src:
        print("define POKEBENCH_SRC con la ruta a src/ del repo PokeBench clonado", file=sys.stderr)
        return 2
    sys.path.insert(0, src)

    from poke_harness.core.features import encode_battle_state

    out_scenarios = []
    for s in build_scenarios():
        vec = encode_battle_state(s["state"])
        assert vec.shape == (351,), vec.shape
        assert float(vec.min()) >= 0.0 and float(vec.max()) <= 1.0
        out_scenarios.append(dict(
            id=s["id"], tab=s["tab"], title=s["title"], subtitle=s["subtitle"],
            explanation=s["explanation"],
            myActive=mon_meta(s["state"].my_active),
            opponent=mon_meta(s["state"].opponent_active),
            actions=s["actions"],
            actionMask=[1.0 if a["legal"] else 0.0 for a in s["actions"]],
            features=[round(float(v), 6) for v in vec],
            featureIndices=dict(myHp=14, oppHp=44),
        ))
        print(f"{s['id']}: vector 351 ok, suma={float(vec.sum()):.2f}")

    onnx_path = ROOT / "model" / "pokebench-ref.onnx"
    data = dict(
        model=dict(
            name="PokeBench-Ref",
            source="https://github.com/FabioBuron/PokeBench",
            parameters=107336,
            inputDim=351,
            actions=9,
            onnxBytes=onnx_path.stat().st_size if onnx_path.exists() else None,
            checkpointBytes=452469,
        ),
        scenarios=out_scenarios,
    )
    out = ROOT / "data" / "scenarios.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"escrito {out} ({out.stat().st_size} bytes, {len(out_scenarios)} escenarios)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
