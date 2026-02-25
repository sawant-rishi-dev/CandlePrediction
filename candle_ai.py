# ============================================================================
#  CANDLE COMBUSTION AI MODEL — INTERACTIVE EDITION
#  Physics Engine + Dataset Generator + ML Training + Live Simulation
# ============================================================================
#  Requirements: pip install numpy pandas scikit-learn matplotlib seaborn joblib
# ============================================================================

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend (safe for all OS)
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os
import time
import sys
from datetime import datetime, timedelta

warnings.filterwarnings('ignore')

# ───────────────────────────────────────────────────
# SECTION 1: WAX THERMOCHEMICAL DATABASE
# ───────────────────────────────────────────────────

WAX_DATABASE = {
    "paraffin": {
        "formula_C": 25, "formula_H": 52,
        "molecular_weight": 352.7,
        "density": 0.90,
        "heat_of_combustion": 46000,
        "heat_of_fusion": 200,
        "heat_of_vaporization": 250,
        "specific_heat_liquid": 2.5,
        "melting_point": 60,
        "vaporization_temp": 300,
        "thermal_conductivity": 0.25,
        "soot_tendency_factor": 1.0,
        "min_o2_extinction": 0.155,
        "label": 0
    },
    "soy": {
        "formula_C": 57, "formula_H": 110,
        "molecular_weight": 879.5,
        "density": 0.92,
        "heat_of_combustion": 37000,
        "heat_of_fusion": 160,
        "heat_of_vaporization": 220,
        "specific_heat_liquid": 2.3,
        "melting_point": 50,
        "vaporization_temp": 280,
        "thermal_conductivity": 0.22,
        "soot_tendency_factor": 0.7,
        "min_o2_extinction": 0.150,
        "label": 1
    },
    "beeswax": {
        "formula_C": 46, "formula_H": 92,
        "molecular_weight": 649.2,
        "density": 0.96,
        "heat_of_combustion": 42000,
        "heat_of_fusion": 175,
        "heat_of_vaporization": 240,
        "specific_heat_liquid": 2.4,
        "melting_point": 63,
        "vaporization_temp": 310,
        "thermal_conductivity": 0.24,
        "soot_tendency_factor": 0.85,
        "min_o2_extinction": 0.158,
        "label": 2
    },
    "palm": {
        "formula_C": 51, "formula_H": 98,
        "molecular_weight": 807.4,
        "density": 0.91,
        "heat_of_combustion": 39000,
        "heat_of_fusion": 180,
        "heat_of_vaporization": 230,
        "specific_heat_liquid": 2.35,
        "melting_point": 55,
        "vaporization_temp": 290,
        "thermal_conductivity": 0.23,
        "soot_tendency_factor": 0.8,
        "min_o2_extinction": 0.152,
        "label": 3
    },
    "gel": {
        "formula_C": 30, "formula_H": 62,
        "molecular_weight": 422.8,
        "density": 0.85,
        "heat_of_combustion": 44000,
        "heat_of_fusion": 140,
        "heat_of_vaporization": 200,
        "specific_heat_liquid": 2.2,
        "melting_point": 45,
        "vaporization_temp": 270,
        "thermal_conductivity": 0.20,
        "soot_tendency_factor": 0.9,
        "min_o2_extinction": 0.148,
        "label": 4
    }
}


# ───────────────────────────────────────────────────
# SECTION 2: CANDLE COMBUSTION PHYSICS ENGINE
# ───────────────────────────────────────────────────

class CandleCombustionEngine:
    """Physics-based candle combustion calculator."""

    def __init__(self):
        self.wax_db = WAX_DATABASE

    def get_wax_properties(self, wax_type):
        wax_type = wax_type.lower().strip()
        if wax_type not in self.wax_db:
            raise ValueError(
                f"Unknown wax: '{wax_type}'. "
                f"Choose from: {list(self.wax_db.keys())}"
            )
        return self.wax_db[wax_type]

    def stoichiometric_analysis(self, wax_props):
        n_C = wax_props["formula_C"]
        n_H = wax_props["formula_H"]
        M_w = wax_props["molecular_weight"]
        moles_O2 = n_C + n_H / 4.0
        s = (moles_O2 * 32.0) / M_w
        co2_yield = (n_C * 44.0) / M_w
        h2o_yield = (n_H / 2.0 * 18.0) / M_w
        afr = s / 0.233
        return {
            "moles_O2_per_mol_fuel": moles_O2,
            "stoichiometric_ratio_s": s,
            "co2_yield_per_g_fuel": co2_yield,
            "h2o_yield_per_g_fuel": h2o_yield,
            "air_fuel_ratio": afr
        }

    def effective_heat_of_gasification(self, wax_props, T_ambient):
        L_fus = wax_props["heat_of_fusion"]
        cp_l = wax_props["specific_heat_liquid"]
        T_m = wax_props["melting_point"]
        T_v = wax_props["vaporization_temp"]
        L_vap = wax_props["heat_of_vaporization"]
        sensible_solid = 1.8 * max(0, T_m - T_ambient)
        return sensible_solid + L_fus + cp_l * (T_v - T_m) + L_vap

    def spalding_b_number(self, wax_props, stoich, L_eff,
                          O2_fraction, T_ambient):
        Y_O2 = O2_fraction * (32.0 / 29.0)
        delta_Hc = wax_props["heat_of_combustion"]
        s = stoich["stoichiometric_ratio_s"]
        T_v = wax_props["vaporization_temp"]
        cp_air = 1.1
        numerator = Y_O2 * delta_Hc / s + cp_air * (T_ambient - T_v)
        return max(numerator / L_eff, 0.1)

    def calculate_candle_mass(self, diameter_cm, length_cm, density):
        radius = diameter_cm / 2.0
        volume = np.pi * radius**2 * length_cm
        return density * volume, volume

    def calculate_burn_rate(self, wick_diameter_mm, B_number,
                            wax_props, diameter_cm,
                            pressure_atm, O2_fraction):
        wick_factor = wick_diameter_mm * 1.0
        b_factor = np.log(1 + B_number)
        pressure_factor = pressure_atm ** 0.3
        o2_factor = (O2_fraction / 0.21) ** 0.5
        combustion_eff = wax_props["heat_of_combustion"] / 46000.0
        wick_ratio = wick_diameter_mm / (diameter_cm * 10)
        pool_factor = min(1.0, wick_ratio * 15)
        soot_factor = 0.9 + 0.1 * wax_props["soot_tendency_factor"]
        burn_rate_mg_s = (wick_factor * b_factor * pressure_factor *
                          o2_factor * combustion_eff * pool_factor *
                          soot_factor)
        return float(np.clip(burn_rate_mg_s * 3.6, 1.0, 30.0))

    def calculate_flame_height(self, burn_rate_g_hr,
                               wick_diameter_mm,
                               O2_fraction, pressure_atm):
        burn_rate_mg_s = burn_rate_g_hr / 3.6
        base_height = 1.1 * burn_rate_mg_s
        wick_effect = (2.0 / wick_diameter_mm) ** 0.3
        o2_effect = (O2_fraction / 0.21) ** 0.2
        p_effect = (1.0 / pressure_atm) ** 0.5
        return float(np.clip(
            base_height * wick_effect * o2_effect * p_effect,
            0.5, 8.0
        ))

    def calculate_flame_temperature(self, O2_fraction, pressure_atm):
        T_flame = 1400 + 800 * (O2_fraction - 0.21)
        T_flame *= pressure_atm ** 0.05
        return float(np.clip(T_flame, 800, 2200))

    def calculate_thermal_power(self, burn_rate_g_hr,
                                heat_of_combustion,
                                combustion_efficiency=0.85):
        burn_rate_kg_s = burn_rate_g_hr / (3600 * 1000)
        return burn_rate_kg_s * heat_of_combustion * 1000 * combustion_efficiency

    def calculate_melt_pool(self, diameter_cm, wick_diameter_mm,
                            thermal_power, wax_props):
        heat_feedback_fraction = 0.25
        Q_feedback = thermal_power * heat_feedback_fraction
        k = wax_props["thermal_conductivity"]
        T_m = wax_props["melting_point"]
        r_wick = wick_diameter_mm / 20.0
        delta_T = 300 - T_m
        if Q_feedback > 0 and k > 0:
            melt_radius = r_wick * np.exp(
                Q_feedback / (2 * np.pi * k * 0.5 * delta_T)
            )
            melt_radius = min(melt_radius, diameter_cm / 2.0)
        else:
            melt_radius = r_wick * 2
        melt_pool_diameter = 2 * melt_radius
        melt_pool_depth = min(1.5, melt_pool_diameter * 0.2)
        fuel_utilization = min(
            1.0, (melt_pool_diameter / diameter_cm) ** 1.5
        )
        return {
            "melt_pool_diameter_cm": melt_pool_diameter,
            "melt_pool_depth_cm": melt_pool_depth,
            "fuel_utilization": fuel_utilization
        }

    def check_extinction(self, O2_fraction, wax_props,
                         remaining_mass, burn_rate,
                         room_volume_m3=None):
        """
        Check if candle should extinguish.
        Returns (is_extinct, reason)
        """
        reasons = []
        min_o2 = wax_props.get("min_o2_extinction", 0.155)

        # Check O2 level
        if O2_fraction <= min_o2:
            reasons.append(
                f"O2 too low ({O2_fraction*100:.1f}% <= "
                f"{min_o2*100:.1f}%)"
            )

        # Check remaining mass
        if remaining_mass <= 0.5:
            reasons.append(
                f"Wax depleted ({remaining_mass:.2f}g remaining)"
            )

        # Check if burn rate is too low to sustain flame
        if burn_rate < 0.3:
            reasons.append(
                f"Burn rate too low ({burn_rate:.2f} g/hr)"
            )

        if reasons:
            return True, "; ".join(reasons)
        return False, "Burning normally"

    def full_analysis(self, diameter_cm, length_cm,
                      wick_diameter_mm, wax_type,
                      O2_concentration, pressure_atm,
                      ambient_temp_C):
        wax = self.get_wax_properties(wax_type)
        stoich = self.stoichiometric_analysis(wax)
        mass, volume = self.calculate_candle_mass(
            diameter_cm, length_cm, wax["density"]
        )
        L_eff = self.effective_heat_of_gasification(wax, ambient_temp_C)
        B = self.spalding_b_number(
            wax, stoich, L_eff, O2_concentration, ambient_temp_C
        )
        burn_rate = self.calculate_burn_rate(
            wick_diameter_mm, B, wax, diameter_cm,
            pressure_atm, O2_concentration
        )
        flame_height = self.calculate_flame_height(
            burn_rate, wick_diameter_mm,
            O2_concentration, pressure_atm
        )
        flame_temp = self.calculate_flame_temperature(
            O2_concentration, pressure_atm
        )
        thermal_power = self.calculate_thermal_power(
            burn_rate, wax["heat_of_combustion"]
        )
        melt_pool = self.calculate_melt_pool(
            diameter_cm, wick_diameter_mm, thermal_power, wax
        )
        effective_mass = mass * melt_pool["fuel_utilization"]
        burn_duration = effective_mass / burn_rate if burn_rate > 0 else 0
        co2_rate = burn_rate * stoich["co2_yield_per_g_fuel"]
        h2o_rate = burn_rate * stoich["h2o_yield_per_g_fuel"]
        total_co2 = effective_mass * stoich["co2_yield_per_g_fuel"]
        total_h2o = effective_mass * stoich["h2o_yield_per_g_fuel"]
        comb_eff = float(np.clip(
            0.80 + 0.4 * (O2_concentration - 0.16), 0.6, 0.99
        ))
        is_extinct, reason = self.check_extinction(
            O2_concentration, wax, mass, burn_rate
        )

        return {
            "diameter_cm": diameter_cm,
            "length_cm": length_cm,
            "wick_diameter_mm": wick_diameter_mm,
            "wax_type": wax_type,
            "wax_label": wax["label"],
            "O2_concentration": O2_concentration,
            "pressure_atm": pressure_atm,
            "ambient_temp_C": ambient_temp_C,
            "candle_mass_g": round(mass, 2),
            "stoichiometric_ratio": round(stoich["stoichiometric_ratio_s"], 3),
            "air_fuel_ratio": round(stoich["air_fuel_ratio"], 2),
            "L_eff_kJ_kg": round(L_eff, 1),
            "B_number": round(B, 3),
            "burn_rate_g_hr": round(burn_rate, 3),
            "flame_height_cm": round(flame_height, 2),
            "flame_temp_C": round(flame_temp, 1),
            "thermal_power_W": round(thermal_power, 2),
            "melt_pool_diam_cm": round(melt_pool["melt_pool_diameter_cm"], 2),
            "fuel_utilization": round(melt_pool["fuel_utilization"], 3),
            "burn_duration_hr": round(burn_duration, 2),
            "co2_rate_g_hr": round(co2_rate, 3),
            "h2o_rate_g_hr": round(h2o_rate, 3),
            "total_co2_g": round(total_co2, 2),
            "total_h2o_g": round(total_h2o, 2),
            "combustion_efficiency": round(comb_eff, 3),
            "is_extinct": is_extinct,
            "extinction_reason": reason
        }


# ───────────────────────────────────────────────────
# SECTION 3: REAL-TIME BURN SIMULATOR
# ───────────────────────────────────────────────────

class CandleBurnSimulator:
    """
    Simulates candle burning over time with
    O2 depletion in enclosed spaces.
    Tracks when and why the candle goes off.
    """

    def __init__(self, engine):
        self.engine = engine
        self.history = []

    def draw_candle(self, remaining_pct, flame_height_cm,
                    is_burning, elapsed_str, mass_g,
                    burn_rate, flame_temp, o2_pct, co2_total):
        """Draw ASCII candle in terminal."""

        # Flame art based on height
        if not is_burning:
            flame = [
                "       ",
                "   💨  ",
                "  smoke",
                "       ",
            ]
        elif flame_height_cm > 4.0:
            flame = [
                "    .    ",
                "   )🔥(  ",
                "  )🟡🟡( ",
                "  )🟠🟠( ",
                "   )🔵(  ",
                "    ┃┃   ",
            ]
        elif flame_height_cm > 2.5:
            flame = [
                "   🔥   ",
                "  )🟡(  ",
                "  )🟠(  ",
                "   🔵   ",
                "   ┃┃   ",
            ]
        elif flame_height_cm > 1.0:
            flame = [
                "   🔥   ",
                "  )🟠(  ",
                "   🔵   ",
                "   ┃┃   ",
            ]
        else:
            flame = [
                "   🔥   ",
                "   🔵   ",
                "   ┃┃   ",
            ]

        # Candle body
        bar_width = 20
        filled = int(remaining_pct / 100 * bar_width)
        empty = bar_width - filled

        status = "🟢 BURNING" if is_burning else "🔴 EXTINGUISHED"

        output = []
        output.append("")
        output.append(f"  ╔═══════════════════════════════════════════╗")
        output.append(f"  ║  🕯️  CANDLE BURN SIMULATOR                ║")
        output.append(f"  ╠═══════════════════════════════════════════╣")
        output.append(f"  ║  Time Elapsed : {elapsed_str:<26s}║")
        output.append(f"  ║  Status       : {status:<26s}║")
        output.append(f"  ╠═══════════════════════════════════════════╣")

        for line in flame:
            output.append(f"  ║        {line:<35s}║")

        output.append(f"  ║     ┌────────────────────────┐          ║")
        output.append(f"  ║     │{'█' * filled}{'░' * empty}│ {remaining_pct:5.1f}%  ║")
        output.append(f"  ║     │{'█' * filled}{'░' * empty}│          ║")
        output.append(f"  ║     └────────────────────────┘          ║")
        output.append(f"  ╠═══════════════════════════════════════════╣")
        output.append(f"  ║  Mass Left    : {mass_g:>8.1f} g               ║")
        output.append(f"  ║  Burn Rate    : {burn_rate:>8.2f} g/hr            ║")
        output.append(f"  ║  Flame Height : {flame_height_cm:>8.2f} cm              ║")
        output.append(f"  ║  Flame Temp   : {flame_temp:>8.0f} °C              ║")
        output.append(f"  ║  O₂ Level     : {o2_pct:>8.1f} %               ║")
        output.append(f"  ║  Total CO₂    : {co2_total:>8.1f} g               ║")
        output.append(f"  ╚═══════════════════════════════════════════╝")

        print("\n".join(output))

    def simulate(self, diameter_cm, length_cm,
                 wick_diameter_mm, wax_type,
                 O2_concentration, pressure_atm,
                 ambient_temp_C,
                 room_volume_m3=None,
                 time_step_min=10,
                 animate=True,
                 animation_speed=0.3):
        """
        Run a full burn simulation.

        Parameters:
        -----------
        room_volume_m3 : float or None
            Room volume in m³. If set, O₂ depletes over time
            (enclosed space like a jar). None = open air (infinite).
        time_step_min : float
            Simulation time step in minutes
        animate : bool
            Show animated ASCII candle
        animation_speed : float
            Seconds between animation frames
        """

        wax = self.engine.get_wax_properties(wax_type)
        stoich = self.engine.stoichiometric_analysis(wax)

        initial_mass, _ = self.engine.calculate_candle_mass(
            diameter_cm, length_cm, wax["density"]
        )

        # Melt pool / fuel utilization
        initial_analysis = self.engine.full_analysis(
            diameter_cm, length_cm, wick_diameter_mm,
            wax_type, O2_concentration, pressure_atm,
            ambient_temp_C
        )
        fuel_util = initial_analysis["fuel_utilization"]
        effective_mass = initial_mass * fuel_util

        # State variables
        current_mass = effective_mass
        current_o2 = O2_concentration
        total_co2 = 0.0
        total_h2o = 0.0
        elapsed_min = 0.0
        is_burning = True
        extinction_reason = ""
        self.history = []

        # O₂ depletion setup
        if room_volume_m3 is not None and room_volume_m3 > 0:
            air_density_kg_m3 = (pressure_atm * 101325 * 0.029) / (8.314 * (ambient_temp_C + 273.15))
            total_air_mass_g = air_density_kg_m3 * room_volume_m3 * 1000
            total_o2_mass_g = total_air_mass_g * 0.233
            depleting_o2 = True
        else:
            depleting_o2 = False
            total_o2_mass_g = float('inf')

        print(f"\n  {'='*50}")
        print(f"  🕯️  STARTING CANDLE BURN SIMULATION")
        print(f"  {'='*50}")
        print(f"  Candle: {diameter_cm}cm x {length_cm}cm {wax_type}")
        print(f"  Mass: {initial_mass:.1f}g "
              f"(effective: {effective_mass:.1f}g)")
        print(f"  Wick: {wick_diameter_mm}mm braided cotton")
        print(f"  Environment: {O2_concentration*100:.1f}% O₂, "
              f"{pressure_atm} atm, {ambient_temp_C}°C")
        if depleting_o2:
            print(f"  Room: {room_volume_m3}m³ ENCLOSED "
                  f"(O₂ will deplete!)")
        else:
            print(f"  Room: Open air (infinite O₂)")
        print(f"  Time step: {time_step_min} min")
        print(f"  {'='*50}\n")

        # ─── SIMULATION LOOP ───
        while is_burning and current_mass > 0.5:

            # Calculate current burn parameters
            L_eff = self.engine.effective_heat_of_gasification(
                wax, ambient_temp_C
            )
            B = self.engine.spalding_b_number(
                wax, stoich, L_eff, current_o2, ambient_temp_C
            )
            burn_rate = self.engine.calculate_burn_rate(
                wick_diameter_mm, B, wax, diameter_cm,
                pressure_atm, current_o2
            )
            flame_height = self.engine.calculate_flame_height(
                burn_rate, wick_diameter_mm,
                current_o2, pressure_atm
            )
            flame_temp = self.engine.calculate_flame_temperature(
                current_o2, pressure_atm
            )
            thermal_power = self.engine.calculate_thermal_power(
                burn_rate, wax["heat_of_combustion"]
            )

            # Mass consumed this step
            dt_hr = time_step_min / 60.0
            mass_consumed = burn_rate * dt_hr
            mass_consumed = min(mass_consumed, current_mass)

            # CO₂ and H₂O produced
            co2_produced = mass_consumed * stoich["co2_yield_per_g_fuel"]
            h2o_produced = mass_consumed * stoich["h2o_yield_per_g_fuel"]
            o2_consumed = mass_consumed * stoich["stoichiometric_ratio_s"]

            # Update state
            current_mass -= mass_consumed
            total_co2 += co2_produced
            total_h2o += h2o_produced

            # O₂ depletion in enclosed room
            if depleting_o2:
                total_o2_mass_g -= o2_consumed
                total_o2_mass_g = max(total_o2_mass_g, 0)
                current_o2 = (total_o2_mass_g / total_air_mass_g) / (32.0/29.0)
                current_o2 = max(current_o2, 0.0)

            # Calculate remaining candle height
            remaining_pct = (current_mass / effective_mass) * 100
            remaining_length = length_cm * (current_mass / effective_mass)

            # Time formatting
            hours = int(elapsed_min // 60)
            mins = int(elapsed_min % 60)
            elapsed_str = f"{hours:02d}h {mins:02d}m"

            # Record history
            record = {
                "time_min": elapsed_min,
                "time_hr": round(elapsed_min / 60, 2),
                "mass_remaining_g": round(current_mass, 2),
                "remaining_pct": round(remaining_pct, 1),
                "remaining_length_cm": round(remaining_length, 2),
                "burn_rate_g_hr": round(burn_rate, 3),
                "flame_height_cm": round(flame_height, 2),
                "flame_temp_C": round(flame_temp, 1),
                "thermal_power_W": round(thermal_power, 2),
                "O2_pct": round(current_o2 * 100, 2),
                "co2_cumulative_g": round(total_co2, 2),
                "h2o_cumulative_g": round(total_h2o, 2),
                "is_burning": True
            }
            self.history.append(record)

            # Check extinction
            is_extinct, reason = self.engine.check_extinction(
                current_o2, wax, current_mass, burn_rate
            )

            if is_extinct:
                is_burning = False
                extinction_reason = reason
                record["is_burning"] = False

            # Animate
            if animate:
                # Clear screen
                if os.name == 'nt':
                    os.system('cls')
                else:
                    os.system('clear')

                self.draw_candle(
                    remaining_pct, flame_height,
                    is_burning, elapsed_str,
                    current_mass, burn_rate,
                    flame_temp, current_o2 * 100,
                    total_co2
                )

                if not is_burning:
                    print(f"\n  ⚠️  EXTINCTION: {extinction_reason}")

                time.sleep(animation_speed)

            elapsed_min += time_step_min

        # ─── END OF SIMULATION ───

        # Final extinction record if mass depleted
        if current_mass <= 0.5 and is_burning:
            extinction_reason = "All fuel consumed"
            is_burning = False

        # Final frame
        if animate:
            if os.name == 'nt':
                os.system('cls')
            else:
                os.system('clear')

            hours = int(elapsed_min // 60)
            mins = int(elapsed_min % 60)
            elapsed_str = f"{hours:02d}h {mins:02d}m"

            self.draw_candle(
                max(0, remaining_pct), 0.0,
                False, elapsed_str,
                max(0, current_mass), 0.0,
                ambient_temp_C, current_o2 * 100,
                total_co2
            )

        # ─── RESULTS SUMMARY ───
        total_time_hr = elapsed_min / 60.0

        print(f"\n  {'='*55}")
        print(f"  🏁  SIMULATION COMPLETE")
        print(f"  {'='*55}")
        print(f"  ┌──────────────────────────────────────────────┐")
        print(f"  │  EXTINCTION REPORT                           │")
        print(f"  ├──────────────────────────────────────────────┤")
        print(f"  │  Candle went off at : {total_time_hr:>8.1f} hours          │")
        hrs = int(total_time_hr)
        mns = int((total_time_hr - hrs) * 60)
        print(f"  │                     : {hrs}h {mns}m                  │")
        print(f"  │  Reason             : {extinction_reason:<23s}│")
        print(f"  │  Mass consumed      : {effective_mass - max(0,current_mass):>8.1f} g              │")
        print(f"  │  Mass remaining     : {max(0,current_mass):>8.1f} g              │")
        print(f"  │  Final O₂ level     : {current_o2*100:>8.1f} %             │")
        print(f"  │  Total CO₂ emitted  : {total_co2:>8.1f} g              │")
        print(f"  │  Total H₂O emitted  : {total_h2o:>8.1f} g              │")
        print(f"  └──────────────────────────────────────────────┘")

        return {
            "total_burn_time_hr": round(total_time_hr, 2),
            "extinction_reason": extinction_reason,
            "mass_consumed_g": round(effective_mass - max(0, current_mass), 2),
            "mass_remaining_g": round(max(0, current_mass), 2),
            "final_o2_pct": round(current_o2 * 100, 2),
            "total_co2_g": round(total_co2, 2),
            "total_h2o_g": round(total_h2o, 2),
            "history": self.history
        }

    def save_history(self, filepath="burn_history.csv"):
        """Save simulation history to CSV."""
        if self.history:
            df = pd.DataFrame(self.history)
            df.to_csv(filepath, index=False)
            print(f"  💾 History saved: {filepath}")
            return df
        else:
            print("  No history to save. Run simulate() first.")
            return None

    def plot_simulation(self, filepath="burn_simulation.png"):
        """Plot simulation results."""
        if not self.history:
            print("  No history to plot.")
            return

        df = pd.DataFrame(self.history)

        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle('Candle Burn Simulation Results',
                     fontsize=16, fontweight='bold')

        # 1. Mass vs Time
        axes[0, 0].plot(df['time_hr'], df['mass_remaining_g'],
                        'b-', linewidth=2)
        axes[0, 0].fill_between(df['time_hr'],
                                df['mass_remaining_g'],
                                alpha=0.3)
        axes[0, 0].set_xlabel('Time (hours)')
        axes[0, 0].set_ylabel('Mass (g)')
        axes[0, 0].set_title('Wax Mass Remaining')
        axes[0, 0].grid(True, alpha=0.3)

        # 2. Flame Height vs Time
        axes[0, 1].plot(df['time_hr'], df['flame_height_cm'],
                        'r-', linewidth=2)
        axes[0, 1].set_xlabel('Time (hours)')
        axes[0, 1].set_ylabel('Height (cm)')
        axes[0, 1].set_title('Flame Height')
        axes[0, 1].grid(True, alpha=0.3)

        # 3. Burn Rate vs Time
        axes[0, 2].plot(df['time_hr'], df['burn_rate_g_hr'],
                        'g-', linewidth=2)
        axes[0, 2].set_xlabel('Time (hours)')
        axes[0, 2].set_ylabel('Rate (g/hr)')
        axes[0, 2].set_title('Burn Rate')
        axes[0, 2].grid(True, alpha=0.3)

        # 4. O₂ Level vs Time
        axes[1, 0].plot(df['time_hr'], df['O2_pct'],
                        'purple', linewidth=2)
        axes[1, 0].axhline(y=15.5, color='red',
                           linestyle='--', label='Extinction limit')
        axes[1, 0].set_xlabel('Time (hours)')
        axes[1, 0].set_ylabel('O₂ (%)')
        axes[1, 0].set_title('Oxygen Level')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # 5. CO₂ Cumulative
        axes[1, 1].plot(df['time_hr'], df['co2_cumulative_g'],
                        'brown', linewidth=2)
        axes[1, 1].set_xlabel('Time (hours)')
        axes[1, 1].set_ylabel('CO₂ (g)')
        axes[1, 1].set_title('Cumulative CO₂ Emissions')
        axes[1, 1].grid(True, alpha=0.3)

        # 6. Temperature vs Time
        axes[1, 2].plot(df['time_hr'], df['flame_temp_C'],
                        'orangered', linewidth=2)
        axes[1, 2].set_xlabel('Time (hours)')
        axes[1, 2].set_ylabel('Temperature (°C)')
        axes[1, 2].set_title('Flame Temperature')
        axes[1, 2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        print(f"  📊 Plot saved: {filepath}")
        plt.close()


# ───────────────────────────────────────────────────
# SECTION 4: DATASET GENERATOR
# ───────────────────────────────────────────────────

class CandleDatasetGenerator:
    def __init__(self, seed=42):
        self.engine = CandleCombustionEngine()
        self.rng = np.random.RandomState(seed)

    def random_parameters(self):
        return {
            "diameter_cm": round(self.rng.uniform(2.0, 10.0), 2),
            "length_cm": round(self.rng.uniform(5.0, 30.0), 2),
            "wick_diameter_mm": round(self.rng.uniform(1.0, 4.0), 2),
            "wax_type": self.rng.choice(list(WAX_DATABASE.keys())),
            "O2_concentration": round(self.rng.uniform(0.16, 0.30), 4),
            "pressure_atm": round(self.rng.uniform(0.8, 1.2), 3),
            "ambient_temp_C": round(self.rng.uniform(10.0, 40.0), 1)
        }

    def generate_dataset(self, n_samples=100,
                         add_noise=True, noise_level=0.03):
        records = []
        print(f"\n{'='*60}")
        print(f"  GENERATING DATASET: {n_samples} samples")
        print(f"{'='*60}")

        for i in range(n_samples):
            params = self.random_parameters()
            try:
                result = self.engine.full_analysis(**params)
                if add_noise:
                    for key in ["burn_rate_g_hr", "flame_height_cm",
                                "flame_temp_C", "thermal_power_W",
                                "burn_duration_hr", "co2_rate_g_hr",
                                "total_co2_g"]:
                        noise = self.rng.normal(1.0, noise_level)
                        result[key] = round(result[key] * noise, 3)
                result["sample_id"] = i + 1
                # Remove non-numeric fields that break ML
                result.pop("is_extinct", None)
                result.pop("extinction_reason", None)
                records.append(result)
            except Exception as e:
                print(f"  [WARN] Sample {i+1}: {e}")
                continue
            if (i + 1) % 25 == 0:
                print(f"  Generated {i+1}/{n_samples}...")

        df = pd.DataFrame(records)
        col_order = [
            "sample_id", "diameter_cm", "length_cm",
            "wick_diameter_mm", "wax_type", "wax_label",
            "O2_concentration", "pressure_atm", "ambient_temp_C",
            "candle_mass_g", "stoichiometric_ratio",
            "air_fuel_ratio", "L_eff_kJ_kg", "B_number",
            "burn_rate_g_hr", "flame_height_cm",
            "flame_temp_C", "thermal_power_W",
            "melt_pool_diam_cm", "fuel_utilization",
            "burn_duration_hr", "co2_rate_g_hr", "h2o_rate_g_hr",
            "total_co2_g", "total_h2o_g", "combustion_efficiency"
        ]
        existing = [c for c in col_order if c in df.columns]
        df = df[existing]
        print(f"\n  Dataset: {len(df)} samples, {df.shape[1]} columns")
        return df


# ───────────────────────────────────────────────────
# SECTION 5: ML MODEL TRAINER
# ───────────────────────────────────────────────────

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score
)
import joblib


class CandleCombustionAI:
    FEATURE_COLUMNS = [
        "diameter_cm", "length_cm", "wick_diameter_mm",
        "wax_label", "O2_concentration",
        "pressure_atm", "ambient_temp_C"
    ]
    TARGET_COLUMNS = [
        "burn_rate_g_hr", "flame_height_cm",
        "burn_duration_hr", "total_co2_g",
        "flame_temp_C", "thermal_power_W"
    ]

    def __init__(self):
        self.models = {}
        self.scalers = {"X": StandardScaler(), "y": StandardScaler()}
        self.is_trained = False
        self.training_history = {}
        self.best_model_name = None

    def prepare_data(self, df, test_size=0.2):
        print(f"\n{'='*60}")
        print("  PREPARING DATA")
        print(f"{'='*60}")
        X = df[self.FEATURE_COLUMNS].copy()
        y = df[self.TARGET_COLUMNS].copy()

        for f in self.FEATURE_COLUMNS:
            print(f"    {f}: [{X[f].min():.2f} — {X[f].max():.2f}]")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        X_train_s = self.scalers["X"].fit_transform(X_train)
        X_test_s = self.scalers["X"].transform(X_test)
        y_train_s = self.scalers["y"].fit_transform(y_train)
        y_test_s = self.scalers["y"].transform(y_test)

        print(f"  Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")

        self.data = {
            "X_train": X_train, "X_test": X_test,
            "y_train": y_train, "y_test": y_test,
            "X_train_scaled": X_train_s, "X_test_scaled": X_test_s,
            "y_train_scaled": y_train_s, "y_test_scaled": y_test_s
        }
        return self.data

    def train_all_models(self):
        print(f"\n{'='*60}")
        print("  TRAINING MODELS")
        print(f"{'='*60}")
        d = self.data

        configs = {
            "Random Forest": RandomForestRegressor(
                n_estimators=200, max_depth=15,
                min_samples_split=3, random_state=42, n_jobs=-1
            ),
            "Gradient Boosting": MultiOutputRegressor(
                GradientBoostingRegressor(
                    n_estimators=200, max_depth=6,
                    learning_rate=0.1, random_state=42
                )
            ),
            "Neural Network": MLPRegressor(
                hidden_layer_sizes=(128, 64, 32, 16),
                activation='relu', solver='adam',
                max_iter=2000, learning_rate='adaptive',
                learning_rate_init=0.001, early_stopping=True,
                validation_fraction=0.15, random_state=42
            ),
            "Ridge Regression": MultiOutputRegressor(Ridge(alpha=1.0))
        }

        results = {}
        for name, model in configs.items():
            print(f"\n  Training: {name}...")
            use_scaled = name in ["Neural Network", "Ridge Regression"]

            if use_scaled:
                X_tr, X_te = d["X_train_scaled"], d["X_test_scaled"]
                y_tr = d["y_train_scaled"]
            else:
                X_tr, X_te = d["X_train"], d["X_test"]
                y_tr = d["y_train"]

            model.fit(X_tr, y_tr)
            y_pred = model.predict(X_te)

            if use_scaled:
                y_pred_actual = self.scalers["y"].inverse_transform(y_pred)
            else:
                y_pred_actual = y_pred

            y_test_actual = d["y_test"].values

            metrics = {}
            for i, t in enumerate(self.TARGET_COLUMNS):
                r2 = r2_score(y_test_actual[:, i], y_pred_actual[:, i])
                mae = mean_absolute_error(y_test_actual[:, i], y_pred_actual[:, i])
                mape = np.mean(np.abs(
                    (y_test_actual[:, i] - y_pred_actual[:, i]) /
                    (y_test_actual[:, i] + 1e-8)
                )) * 100
                metrics[t] = {"R2": round(r2, 4), "MAE": round(mae, 4),
                              "MAPE": round(mape, 2)}

            overall_r2 = np.mean([metrics[t]["R2"] for t in self.TARGET_COLUMNS])
            results[name] = {
                "model": model, "metrics": metrics,
                "overall_R2": round(overall_r2, 4),
                "predictions": y_pred_actual
            }
            self.models[name] = model
            print(f"    Overall R² = {overall_r2:.4f}")
            for t in self.TARGET_COLUMNS:
                m = metrics[t]
                print(f"      {t:25s} R²={m['R2']:.3f}  MAE={m['MAE']:.3f}")

        best = max(results, key=lambda k: results[k]["overall_R2"])
        self.best_model_name = best
        self.is_trained = True
        self.training_history = results
        best_r2 = results[best]["overall_R2"]
        print(f"\n  {'='*50}")
        print(f"  BEST MODEL: {best} (R² = {best_r2:.4f})")
        print(f"  {'='*50}")
        return results

    def predict(self, diameter_cm, length_cm,
                wick_diameter_mm, wax_type,
                O2_concentration, pressure_atm,
                ambient_temp_C, model_name=None):
        if not self.is_trained:
            raise RuntimeError("Train models first!")
        if model_name is None:
            model_name = self.best_model_name
        model = self.models[model_name]
        wax_label = WAX_DATABASE[wax_type.lower()]["label"]
        X_input = np.array([[
            diameter_cm, length_cm, wick_diameter_mm,
            wax_label, O2_concentration, pressure_atm,
            ambient_temp_C
        ]])
        if model_name in ["Neural Network", "Ridge Regression"]:
            X_input = self.scalers["X"].transform(X_input)
            y_pred = self.scalers["y"].inverse_transform(
                model.predict(X_input)
            )
        else:
            y_pred = model.predict(X_input)
        return {t: round(float(y_pred[0][i]), 3)
                for i, t in enumerate(self.TARGET_COLUMNS)}

    def save_model(self, filepath="candle_ai_model.pkl"):
        if not self.is_trained:
            return
        joblib.dump({
            "best_model_name": self.best_model_name,
            "model": self.models[self.best_model_name],
            "scaler_X": self.scalers["X"],
            "scaler_y": self.scalers["y"],
            "timestamp": str(datetime.now())
        }, filepath)
        print(f"  Model saved: {filepath}")

    @classmethod
    def load_model(cls, filepath="candle_ai_model.pkl"):
        data = joblib.load(filepath)
        inst = cls()
        inst.best_model_name = data["best_model_name"]
        inst.models[inst.best_model_name] = data["model"]
        inst.scalers["X"] = data["scaler_X"]
        inst.scalers["y"] = data["scaler_y"]
        inst.is_trained = True
        return inst


# ───────────────────────────────────────────────────
# SECTION 6: INTERACTIVE USER INTERFACE
# ───────────────────────────────────────────────────

def get_float(prompt, default, min_val=None, max_val=None):
    """Get float input with default and validation."""
    while True:
        raw = input(f"  {prompt} [{default}]: ").strip()
        if raw == "":
            return default
        try:
            val = float(raw)
            if min_val is not None and val < min_val:
                print(f"    Must be >= {min_val}")
                continue
            if max_val is not None and val > max_val:
                print(f"    Must be <= {max_val}")
                continue
            return val
        except ValueError:
            print("    Enter a valid number.")


def get_choice(prompt, options, default):
    """Get choice from list."""
    while True:
        print(f"  {prompt}")
        for i, opt in enumerate(options, 1):
            marker = " (default)" if opt == default else ""
            print(f"    {i}. {opt}{marker}")
        raw = input(f"  Choice [Enter={default}]: ").strip()
        if raw == "":
            return default
        try:
            idx = int(raw)
            if 1 <= idx <= len(options):
                return options[idx - 1]
        except ValueError:
            if raw.lower() in [o.lower() for o in options]:
                for o in options:
                    if o.lower() == raw.lower():
                        return o
        print("    Invalid choice.")


def interactive_menu():
    """Main interactive menu."""

    engine = CandleCombustionEngine()
    ai_model = None
    dataset = None

    while True:
        print(f"""
    ╔══════════════════════════════════════════════════╗
    ║   🕯️  CANDLE COMBUSTION AI — MAIN MENU           ║
    ╠══════════════════════════════════════════════════╣
    ║                                                  ║
    ║   1. 🔬 Quick Analysis (enter your values)       ║
    ║   2. 🔥 Burn Simulation (watch it burn!)         ║
    ║   3. 🫙 Jar Test (O₂ depletion - when it dies)   ║
    ║   4. 📊 Generate Dataset (100 samples)           ║
    ║   5. 🤖 Train AI Model                           ║
    ║   6. 🎯 AI Prediction (use trained model)        ║
    ║   7. ⚡ Compare Physics vs AI                     ║
    ║   8. 📈 O₂ Sensitivity Study                     ║
    ║   9. ❌ Exit                                      ║
    ║                                                  ║
    ╚══════════════════════════════════════════════════╝
        """)

        choice = input("  Enter choice (1-9): ").strip()

        # ─── OPTION 1: QUICK ANALYSIS ───
        if choice == "1":
            print(f"\n  {'='*50}")
            print("  🔬 QUICK CANDLE ANALYSIS")
            print(f"  {'='*50}")
            print("  Enter your candle parameters (press Enter for defaults):\n")

            diameter = get_float("Candle diameter (cm)", 5.0, 1.0, 20.0)
            length = get_float("Candle length (cm)", 15.0, 2.0, 50.0)
            wick = get_float("Wick diameter (mm)", 2.0, 0.5, 6.0)

            wax_types = list(WAX_DATABASE.keys())
            wax = get_choice("Wax type:", wax_types, "paraffin")

            o2 = get_float("O₂ concentration (%)", 21.0, 10.0, 40.0) / 100
            pressure = get_float("Pressure (atm)", 1.0, 0.5, 2.0)
            temp = get_float("Ambient temperature (°C)", 22.0, -10.0, 50.0)

            print(f"\n  Calculating...\n")

            result = engine.full_analysis(
                diameter, length, wick, wax,
                o2, pressure, temp
            )

            # Display results
            print(f"  ┌─────────────────────────────────────────────────┐")
            print(f"  │  ANALYSIS RESULTS                               │")
            print(f"  ├─────────────────────────────────────────────────┤")
            print(f"  │  Candle Mass        : {result['candle_mass_g']:>10.1f} g             │")
            print(f"  │  Burn Rate          : {result['burn_rate_g_hr']:>10.2f} g/hr          │")
            print(f"  │  Flame Height       : {result['flame_height_cm']:>10.2f} cm            │")
            print(f"  │  Flame Temperature  : {result['flame_temp_C']:>10.0f} °C            │")
            print(f"  │  Thermal Power      : {result['thermal_power_W']:>10.1f} W             │")
            print(f"  │  Melt Pool Diameter : {result['melt_pool_diam_cm']:>10.2f} cm            │")
            print(f"  │  Fuel Utilization   : {result['fuel_utilization']*100:>10.1f} %             │")
            print(f"  ├─────────────────────────────────────────────────┤")
            print(f"  │  🕐 BURN DURATION    : {result['burn_duration_hr']:>10.1f} hours         │")
            hrs = int(result['burn_duration_hr'])
            mns = int((result['burn_duration_hr'] - hrs) * 60)
            print(f"  │                     : {hrs:>5d}h {mns:02d}m              │")
            print(f"  ├─────────────────────────────────────────────────┤")
            print(f"  │  CO₂ Rate           : {result['co2_rate_g_hr']:>10.2f} g/hr          │")
            print(f"  │  Total CO₂          : {result['total_co2_g']:>10.1f} g             │")
            print(f"  │  Total H₂O          : {result['total_h2o_g']:>10.1f} g             │")
            print(f"  │  Air-Fuel Ratio     : {result['air_fuel_ratio']:>10.1f}               │")
            print(f"  │  B-number           : {result['B_number']:>10.3f}               │")
            print(f"  ├─────────────────────────────────────────────────┤")

            if result['is_extinct']:
                print(f"  │  ⚠️  WARNING: {result['extinction_reason']:<34s}│")
            else:
                print(f"  │  ✅ Candle will burn normally                    │")

            print(f"  └─────────────────────────────────────────────────┘")

            input("\n  Press Enter to continue...")

        # ─── OPTION 2: OPEN AIR SIMULATION ───
        elif choice == "2":
            print(f"\n  {'='*50}")
            print("  🔥 BURN SIMULATION (Open Air)")
            print(f"  {'='*50}\n")

            diameter = get_float("Candle diameter (cm)", 5.0, 1.0, 20.0)
            length = get_float("Candle length (cm)", 15.0, 2.0, 50.0)
            wick = get_float("Wick diameter (mm)", 2.0, 0.5, 6.0)
            wax = get_choice("Wax type:", list(WAX_DATABASE.keys()), "paraffin")
            o2 = get_float("O₂ (%)", 21.0, 10.0, 40.0) / 100
            pressure = get_float("Pressure (atm)", 1.0, 0.5, 2.0)
            temp = get_float("Temperature (°C)", 22.0, -10.0, 50.0)
            speed = get_float("Animation speed (seconds/frame)", 0.3, 0.05, 5.0)
            timestep = get_float("Time step (minutes)", 30.0, 1.0, 120.0)

            print("\n  Starting simulation... (Ctrl+C to stop)\n")
            time.sleep(1)

            sim = CandleBurnSimulator(engine)
            try:
                result = sim.simulate(
                    diameter, length, wick, wax,
                    o2, pressure, temp,
                    room_volume_m3=None,
                    time_step_min=timestep,
                    animate=True,
                    animation_speed=speed
                )
                sim.save_history("burn_history_open.csv")
                sim.plot_simulation("burn_simulation_open.png")
            except KeyboardInterrupt:
                print("\n  Simulation stopped by user.")

            input("\n  Press Enter to continue...")

        # ─── OPTION 3: JAR TEST (ENCLOSED) ───
        elif choice == "3":
            print(f"\n  {'='*50}")
            print("  🫙 JAR TEST — Enclosed Space Simulation")
            print("  Watch O₂ deplete until the candle dies!")
            print(f"  {'='*50}\n")

            diameter = get_float("Candle diameter (cm)", 3.0, 1.0, 15.0)
            length = get_float("Candle length (cm)", 10.0, 2.0, 30.0)
            wick = get_float("Wick diameter (mm)", 2.0, 0.5, 6.0)
            wax = get_choice("Wax type:", list(WAX_DATABASE.keys()), "paraffin")
            temp = get_float("Temperature (°C)", 22.0, -10.0, 50.0)

            print(f"\n  Common jar volumes:")
            print(f"    • Small mason jar   : 0.001 m³ (1 liter)")
            print(f"    • Large mason jar   : 0.004 m³ (4 liters)")
            print(f"    • Glass dome        : 0.010 m³ (10 liters)")
            print(f"    • Large bell jar    : 0.030 m³ (30 liters)")
            print(f"    • Small room        : 30.0  m³")
            print(f"    • Bedroom           : 50.0  m³\n")

            room_vol = get_float("Container volume (m³)", 0.01, 0.0005, 200.0)
            speed = get_float("Animation speed (sec/frame)", 0.4, 0.05, 5.0)
            timestep = get_float("Time step (minutes)", 1.0, 0.1, 60.0)

            print(f"\n  Starting jar test...")
            print(f"  Container: {room_vol*1000:.1f} liters")
            print(f"  The candle WILL go out when O₂ drops below ~15.5%\n")
            time.sleep(2)

            sim = CandleBurnSimulator(engine)
            try:
                result = sim.simulate(
                    diameter, length, wick, wax,
                    0.21, 1.0, temp,
                    room_volume_m3=room_vol,
                    time_step_min=timestep,
                    animate=True,
                    animation_speed=speed
                )
                sim.save_history("burn_history_jar.csv")
                sim.plot_simulation("burn_simulation_jar.png")
            except KeyboardInterrupt:
                print("\n  Simulation stopped by user.")

            input("\n  Press Enter to continue...")

        # ─── OPTION 4: GENERATE DATASET ───
        elif choice == "4":
            print(f"\n  {'='*50}")
            print("  📊 GENERATE TRAINING DATASET")
            print(f"  {'='*50}\n")

            n = int(get_float("Number of samples", 100, 10, 10000))
            noise = get_float("Noise level (%)", 3.0, 0, 20) / 100

            gen = CandleDatasetGenerator(seed=42)
            dataset = gen.generate_dataset(n, add_noise=True,
                                           noise_level=noise)
            dataset.to_csv("candle_combustion_dataset.csv", index=False)
            print(f"\n  💾 Saved: candle_combustion_dataset.csv")
            print(f"\n  Preview (first 5 rows):")
            print(dataset.head().to_string(index=False))

            input("\n  Press Enter to continue...")

        # ─── OPTION 5: TRAIN AI MODEL ───
        elif choice == "5":
            print(f"\n  {'='*50}")
            print("  🤖 TRAIN AI MODEL")
            print(f"  {'='*50}\n")

            if dataset is None:
                csv_path = "candle_combustion_dataset.csv"
                if os.path.exists(csv_path):
                    print(f"  Loading existing dataset: {csv_path}")
                    dataset = pd.read_csv(csv_path)
                else:
                    print("  No dataset found. Generating 100 samples...")
                    gen = CandleDatasetGenerator(seed=42)
                    dataset = gen.generate_dataset(100)
                    dataset.to_csv(csv_path, index=False)

            ai_model = CandleCombustionAI()
            data = ai_model.prepare_data(dataset)
            results = ai_model.train_all_models()

            # Print comparison
            print(f"\n  {'='*70}")
            print("  MODEL COMPARISON")
            print(f"  {'='*70}")
            print(f"  {'Model':<25s} {'R²':>8s} {'Burn Rate':>12s}"
                  f" {'Flame H':>10s} {'Duration':>10s}")
            print(f"  {'-'*65}")
            for name, res in results.items():
                m = res["metrics"]
                star = " *" if name == ai_model.best_model_name else ""
                print(f"  {name:<25s} {res['overall_R2']:>8.4f}"
                      f" {m['burn_rate_g_hr']['R2']:>12.4f}"
                      f" {m['flame_height_cm']['R2']:>10.4f}"
                      f" {m['burn_duration_hr']['R2']:>10.4f}{star}")

            ai_model.save_model("candle_ai_model.pkl")
            input("\n  Press Enter to continue...")

        # ─── OPTION 6: AI PREDICTION ───
        elif choice == "6":
            print(f"\n  {'='*50}")
            print("  🎯 AI PREDICTION")
            print(f"  {'='*50}\n")

            if ai_model is None or not ai_model.is_trained:
                if os.path.exists("candle_ai_model.pkl"):
                    print("  Loading saved AI model...")
                    ai_model = CandleCombustionAI.load_model(
                        "candle_ai_model.pkl"
                    )
                else:
                    print("  ⚠️  No trained model. Use option 5 first.")
                    input("  Press Enter to continue...")
                    continue

            print("  Enter candle parameters:\n")
            diameter = get_float("Diameter (cm)", 5.0, 1.0, 20.0)
            length = get_float("Length (cm)", 15.0, 2.0, 50.0)
            wick = get_float("Wick diameter (mm)", 2.0, 0.5, 6.0)
            wax = get_choice("Wax:", list(WAX_DATABASE.keys()), "paraffin")
            o2 = get_float("O₂ (%)", 21.0, 10.0, 40.0) / 100
            pressure = get_float("Pressure (atm)", 1.0, 0.5, 2.0)
            temp = get_float("Temperature (°C)", 22.0, -10.0, 50.0)

            pred = ai_model.predict(
                diameter, length, wick, wax,
                o2, pressure, temp
            )

            print(f"\n  ┌──────────────────────────────────────┐")
            print(f"  │  AI MODEL PREDICTION                  │")
            print(f"  │  (Model: {ai_model.best_model_name:<28s}│")
            print(f"  ├──────────────────────────────────────┤")
            for key, val in pred.items():
                unit_map = {
                    "burn_rate_g_hr": "g/hr",
                    "flame_height_cm": "cm",
                    "burn_duration_hr": "hours",
                    "total_co2_g": "g",
                    "flame_temp_C": "°C",
                    "thermal_power_W": "W"
                }
                unit = unit_map.get(key, "")
                label = key.replace("_", " ").title()
                print(f"  │  {label:<22s}: {val:>8.2f} {unit:<5s} │")
            print(f"  └──────────────────────────────────────┘")

            input("\n  Press Enter to continue...")

        # ─── OPTION 7: COMPARE PHYSICS vs AI ───
        elif choice == "7":
            print(f"\n  {'='*50}")
            print("  ⚡ COMPARE: Physics Engine vs AI Model")
            print(f"  {'='*50}\n")

            if ai_model is None or not ai_model.is_trained:
                if os.path.exists("candle_ai_model.pkl"):
                    ai_model = CandleCombustionAI.load_model(
                        "candle_ai_model.pkl"
                    )
                else:
                    print("  Train AI model first (option 5).")
                    input("  Press Enter...")
                    continue

            print("  Enter candle parameters:\n")
            diameter = get_float("Diameter (cm)", 5.0, 1.0, 20.0)
            length = get_float("Length (cm)", 15.0, 2.0, 50.0)
            wick = get_float("Wick (mm)", 2.0, 0.5, 6.0)
            wax = get_choice("Wax:", list(WAX_DATABASE.keys()), "paraffin")
            o2 = get_float("O₂ (%)", 21.0, 10.0, 40.0) / 100
            pressure = get_float("Pressure (atm)", 1.0, 0.5, 2.0)
            temp = get_float("Temperature (°C)", 22.0, -10.0, 50.0)

            physics = engine.full_analysis(
                diameter, length, wick, wax, o2, pressure, temp
            )
            ai_pred = ai_model.predict(
                diameter, length, wick, wax, o2, pressure, temp
            )

            print(f"\n  ┌─────────────────────────────────────────────────────┐")
            print(f"  │  {'Parameter':<22s} {'Physics':>10s} {'AI':>10s} {'Diff%':>8s}  │")
            print(f"  ├─────────────────────────────────────────────────────┤")

            compare = [
                ("burn_rate_g_hr", "Burn Rate (g/hr)"),
                ("flame_height_cm", "Flame Height (cm)"),
                ("burn_duration_hr", "Burn Duration (hr)"),
                ("total_co2_g", "Total CO₂ (g)"),
                ("flame_temp_C", "Flame Temp (°C)"),
                ("thermal_power_W", "Power (W)")
            ]
            for key, label in compare:
                p = physics[key]
                a = ai_pred.get(key, 0)
                diff = abs(a - p) / (p + 1e-8) * 100
                print(f"  │  {label:<22s} {p:>10.2f} {a:>10.2f} {diff:>7.1f}%  │")
            print(f"  └─────────────────────────────────────────────────────┘")

            input("\n  Press Enter to continue...")

        # ─── OPTION 8: O₂ SENSITIVITY ───
        elif choice == "8":
            print(f"\n  {'='*50}")
            print("  📈 O₂ SENSITIVITY STUDY")
            print(f"  {'='*50}\n")

            diameter = get_float("Diameter (cm)", 5.0, 1.0, 20.0)
            length = get_float("Length (cm)", 15.0, 2.0, 50.0)
            wick = get_float("Wick (mm)", 2.0, 0.5, 6.0)
            wax = get_choice("Wax:", list(WAX_DATABASE.keys()), "paraffin")

            print(f"\n  {'O₂%':>5s} {'BurnRate':>10s} {'FlameH':>8s}"
                  f" {'Duration':>10s} {'CO₂':>10s} {'FlameT':>8s} {'Status':>12s}")
            print(f"  {'-'*68}")

            wax_props = engine.get_wax_properties(wax)
            min_o2 = wax_props["min_o2_extinction"]

            for o2_pct in range(12, 32, 1):
                o2 = o2_pct / 100.0
                result = engine.full_analysis(
                    diameter, length, wick, wax,
                    o2, 1.0, 22.0
                )
                status = "EXTINCT" if result["is_extinct"] else "Burning"
                marker = " <<<" if o2_pct == 21 else ""
                if result["is_extinct"]:
                    status_str = f"{'🔴 '+status:>12s}"
                else:
                    status_str = f"{'🟢 '+status:>12s}"

                print(f"  {o2_pct:>4d}% {result['burn_rate_g_hr']:>10.2f}"
                      f" {result['flame_height_cm']:>8.2f}"
                      f" {result['burn_duration_hr']:>10.1f}"
                      f" {result['total_co2_g']:>10.1f}"
                      f" {result['flame_temp_C']:>8.0f}"
                      f" {status_str}{marker}")

            input("\n  Press Enter to continue...")

        # ─── OPTION 9: EXIT ───
        elif choice == "9":
            print("\n  👋 Goodbye!\n")
            break

        else:
            print("  Invalid choice. Enter 1-9.")


# ───────────────────────────────────────────────────
# SECTION 7: MAIN
# ───────────────────────────────────────────────────

def main():
    """Entry point."""
    print("""
    ╔══════════════════════════════════════════════════╗
    ║                                                  ║
    ║   🕯️  CANDLE COMBUSTION AI                        ║
    ║   Physics Engine + ML Model + Simulator          ║
    ║                                                  ║
    ║   Version 2.0 — Interactive Edition              ║
    ║                                                  ║
    ╚══════════════════════════════════════════════════╝
    """)

    # Ask user what they want to do
    print("  How would you like to start?")
    print("    1. Interactive Menu (recommended)")
    print("    2. Auto-run full pipeline (generate + train + simulate)")
    print()
    mode = input("  Choice [1]: ").strip()

    if mode == "2":
        # ── AUTO PIPELINE ──
        print("\n  Running full pipeline...\n")
        engine = CandleCombustionEngine()

        # Generate dataset
        gen = CandleDatasetGenerator(seed=42)
        df = gen.generate_dataset(100)
        df.to_csv("candle_combustion_dataset.csv", index=False)

        # Train models
        ai = CandleCombustionAI()
        data = ai.prepare_data(df)
        ai.train_all_models()
        ai.save_model("candle_ai_model.pkl")

        # Quick simulation
        print("\n  Running demo simulation...")
        sim = CandleBurnSimulator(engine)
        sim.simulate(
            5.0, 15.0, 2.0, "paraffin",
            0.21, 1.0, 22.0,
            room_volume_m3=0.01,
            time_step_min=1.0,
            animate=True,
            animation_speed=0.2
        )
        sim.save_history()
        sim.plot_simulation()

        print("\n  Pipeline complete! Files saved.")
        input("  Press Enter for interactive menu...")

        interactive_menu()
    else:
        interactive_menu()


if __name__ == "__main__":
    main()