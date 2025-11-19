import pvlib
import pandas as pd
import numpy as np
from pvlib import location, pvsystem, modelchain, temperature, inverter
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d
import warnings

# ===========================
# PV System configuration
# ===========================

class SystemConfig:
    """PV System configuration parameters"""
    
    # Location (Houston Community College Katy campus)
    LAT, LON = 29.83254, -95.73237
    TZ = 'US/Central'
    ALTITUDE = 45  # meters
    
    # Solar Array Module specifications
    MODULE = {
        'Name': '550W Module',
        'Technology': 'Mono-c-Si',
        'Bifacial': 0,
        'STC': 550.0,
        'PTC': 510.0,
        'T_NOCT': 45,
        'A_c': 2.10,
        'N_s': 144,
        'I_sc_ref': 13.2,
        'V_oc_ref': 46.9,
        'I_mp_ref': 12.6,
        'V_mp_ref': 43.7,
        'alpha_sc': 0.0045,
        'beta_oc': -0.132,
        'a_ref': 1.8,
        'I_L_ref': 13.3,
        'I_o_ref': 1e-10,
        'R_s': 0.25,
        'R_sh_ref': 350,
        'Adjust': 0,
        'gamma_r': -0.35,
        'Version': 'NRELv1',
    }
    
    # Inverter specifications
    INVERTER = {
        'Name': '2kW 48V Inverter',
        'Paco': 3000,   # Rated continuous AC output power
        'Pdco': 2220,   # DC-rated maximum power — typically = continuous AC / efficiency; 2000W / 0.90 ≈ 2220W
        'Vdco': 48,
        'Pso': 10,
        'C0': -0.000010,
        'C1': -0.000002,
        'C2': 0.0004,
        'C3': -0.015,
        'Pnt': 0.5
    }
    
    # Charge Controller specifications
    CHARGE_CONTROLLER = {
        'Name': 'MPPT 40A Charge Controller',
        'P_rated': 1920,           # Rated output power (W) = 48 V × 40 A = 1920 W.
        'Efficiency': 0.96,        # MPPT conversion efficiency (96%)
        'V_in_max': 150,           # Maximum PV input voltage (V)
        'V_out_nom': 48,           # Nominal battery/output voltage (V)
        'I_max': 40,               # Maximum output current (A)
        'V_derating_factor': 0.75,  # 75% of max voltage for safety
        'I_derating_factor': 1.25   # 125% of max current for safety
    }
    
    # Derived Safe Operating Limits
    CHARGE_CONTROLLER['V_array_max_allowed'] = CHARGE_CONTROLLER['V_in_max'] * CHARGE_CONTROLLER['V_derating_factor']
    CHARGE_CONTROLLER['I_array_max_allowed'] = CHARGE_CONTROLLER['I_max'] / CHARGE_CONTROLLER['I_derating_factor']
    
    # Array configuration
    MODULES_PER_STRING = 2
    STRINGS_IN_PARALLEL = 2
    SURFACE_TILT = 29.83254 # degrees from horizontal
    SURFACE_AZIMUTH = 180   # horizontal angle of panel orientation 
    
    # Battery configuration
    BATTERY = {
        'capacity_kwh': 7.2,
        'power_kw': 5.0,
        'voltage': 48,
        'efficiency_round_trip': 0.90,
        'soc_min': 0.10,
        'soc_max': 1.0,
        'initial_soc': 0.50,
    }
    
    # Load profile
    LOAD = {
        'base_load_kw': 1.692,  # Base load (lower bound of load range) (kW)
        'peak_morning_kw': 2.0, # Morning instantaneous peak (upper bound of load range) (estimated peak instantaneous load is 1.692 kW) (6-9am)
        'peak_evening_kw': 2.0, # Evening instantaneous peak (5-10pm)
    }
    
    # Simulation parameters
    START_DATE = '2024-06-21'
    END_DATE = '2024-06-24'
    FREQ = '15min'

# ===========================
# Validation Function
# ===========================

def validate_pv_array(panel_vmp, panel_imp, panel_voc, n_series, n_parallel, controller=SystemConfig.CHARGE_CONTROLLER):
    """
    Validates whether the PV array configuration is within the safe operating range
    of the given charge controller specifications.
    Parameters:
        panel_vmp (float): Panel voltage at maximum power point (V)
        panel_imp (float): Panel current at maximum power point (A)
        panel_voc (float): Panel open-circuit voltage (V)
        n_series (int): Number of panels connected in series per string
        n_parallel (int): Number of strings connected in parallel
        controller (dict): Charge controller configuration dictionary
    Returns:
        dict: Validation summary with safety status and key computed values
    """

    # Compute array characteristics
    vmp_total = panel_vmp * n_series
    voc_total = panel_voc * n_series
    imp_total = panel_imp * n_parallel
    p_array = vmp_total * imp_total
    # Controller limits
    v_limit = controller['V_array_max_allowed']
    i_limit = controller['I_array_max_allowed']
    p_limit = controller['P_rated']
    # Check compliance
    voltage_ok = voc_total <= v_limit
    current_ok = imp_total <= i_limit
    power_ok = p_array <= p_limit

    overall_safe = voltage_ok and current_ok and power_ok
    will_clip = False

    # Check for slight oversizing (<= 120%)
    if not power_ok and p_array <= 1.2 * p_limit:
        warnings.warn(
            f"PV array power ({p_array:.1f} W) exceeds rated controller power ({p_limit:.1f} W) by "
            f"{((p_array/p_limit - 1)*100):.1f}%. DC input will be clipped during peak production.",
            UserWarning
        )
        will_clip = True
        power_ok = True  # allow simulation to run with clipping
        overall_safe = voltage_ok and current_ok and power_ok
    elif not overall_safe:
        # Still raise error for voltage/current violations or excessive power oversizing
        issues = []
        if not voltage_ok:
            issues.append(f"V={voc_total:.1f}V exceeds max {v_limit:.1f}V")
        if not current_ok:
            issues.append(f"I={imp_total:.1f}A exceeds max {i_limit:.1f}A")
        if not power_ok:
            issues.append(f"P={p_array:.1f}W exceeds max {p_limit:.1f}W by more than 20%")
        raise ValueError(
            f"PV array configuration is not safe: {'; '.join(issues)}"
        )

    return {
        'Vmp_total (V)': round(vmp_total, 2),
        'Voc_total (V)': round(voc_total, 2),
        'Imp_total (A)': round(imp_total, 2),
        'P_array (W)': round(p_array, 2),
        'Voltage OK': voltage_ok,
        'Current OK': current_ok,
        'Power OK': power_ok,
        'Overall Safe': overall_safe,
        'Will Clip': will_clip
    }

# ===========================
# System Setup Functions
# ===========================

pv_validation_result = None  # Global variable to store validation result

def create_location():
    """Create location object"""
    return location.Location(
        SystemConfig.LAT, 
        SystemConfig.LON, 
        tz=SystemConfig.TZ, 
        altitude=SystemConfig.ALTITUDE
    )

def create_pv_system():
    """Create PV system object"""
    global pv_validation_result
    temp_params = temperature.TEMPERATURE_MODEL_PARAMETERS['sapm']['open_rack_glass_glass']
    
    # Validate PV array configuration
    validation = validate_pv_array(
        panel_vmp=SystemConfig.MODULE['V_mp_ref'],
        panel_imp=SystemConfig.MODULE['I_mp_ref'],
        panel_voc=SystemConfig.MODULE['V_oc_ref'],
        n_series=SystemConfig.MODULES_PER_STRING,
        n_parallel=SystemConfig.STRINGS_IN_PARALLEL
    )
    pv_validation_result = validation
    
    if not validation['Overall Safe']:
        issues = []
        if not validation['Voltage OK']:
            issues.append(f"Voc_total ({validation['Voc_total (V)']:.1f} V) exceeds V_array_max_allowed ({SystemConfig.CHARGE_CONTROLLER['V_array_max_allowed']:.1f} V)")
        if not validation['Current OK']:
            issues.append(f"Imp_total ({validation['Imp_total (A)']:.1f} A) exceeds I_array_max_allowed ({SystemConfig.CHARGE_CONTROLLER['I_array_max_allowed']:.1f} A)")
        if not validation['Power OK']:
            issues.append(f"P_array ({validation['P_array (W)']:.1f} W) exceeds P_rated ({SystemConfig.CHARGE_CONTROLLER['P_rated']:.1f} W)")
        raise ValueError(f"PV array configuration is not safe: {'; '.join(issues)}")
    

    # The PVSystem class defines a standard set of PV system attributes and modeling functions. This class describes the collection and interactions of PV system components rather than an installed system on the ground. It is typically used in combination with Location and ModelChain objects.
    system = pvsystem.PVSystem(
        surface_tilt=SystemConfig.SURFACE_TILT,
        surface_azimuth=SystemConfig.SURFACE_AZIMUTH,
        module_parameters=SystemConfig.MODULE,
        inverter_parameters=SystemConfig.INVERTER,
        modules_per_string=SystemConfig.MODULES_PER_STRING,
        strings_per_inverter=SystemConfig.STRINGS_IN_PARALLEL,
        temperature_model_parameters=temp_params
    )
    
    return system

# ===========================
# Battery Management System
# ===========================

class SimpleBatteryModel:
    """Simple battery model with charge controller clipping"""
    
    def __init__(self, config):
        self.capacity_wh = config['capacity_kwh'] * 1000
        self.power_w = config['power_kw'] * 1000
        self.efficiency = config['efficiency_round_trip'] ** 0.5
        self.soc_min = config['soc_min']
        self.soc_max = config['soc_max']
        self.soc = config['initial_soc']
        
        self.soc_history = []
        self.charge_history = []
        self.discharge_history = []
        self.grid_import_history = []
        self.grid_export_history = []
        self.clipped_power_history = [] 
    
    def step(self, pv_power, load_power, dt_hours=0.25):
        """Simulate one time step with charge controller and clipping logic"""
        net_power = pv_power - load_power
        
        battery_power = 0
        grid_power = 0
        clipped_power = 0
        
        # Apply charge controller efficiency and limits
        cc_efficiency = SystemConfig.CHARGE_CONTROLLER['Efficiency']
        cc_p_rated = SystemConfig.CHARGE_CONTROLLER['P_rated']
        cc_i_max = SystemConfig.CHARGE_CONTROLLER['I_max']
        v_batt = SystemConfig.BATTERY['voltage']
        
        if net_power > 0:  # Excess PV production
            # Clip DC input to charge controller rated power
            if pv_power > cc_p_rated:
                clipped_power = pv_power - cc_p_rated
                pv_to_cc = cc_p_rated
            else:
                pv_to_cc = pv_power
            
            # Calculate power available for battery after CC losses
            pv_to_batt = pv_to_cc * cc_efficiency
            
            # Determine maximum charging power considering all constraints
            max_charge_current = min(
                pv_to_batt,
                cc_i_max * v_batt,
                (self.soc_max - self.soc) * self.capacity_wh / dt_hours
            )
            battery_power = max_charge_current
            energy_stored = battery_power * dt_hours * self.efficiency
            self.soc += energy_stored / self.capacity_wh
            
            # Calculate grid export (excess after battery charging)
            # Account for what was actually used vs what was available
            power_to_battery_before_efficiency = battery_power / cc_efficiency
            remaining_pv = pv_to_cc - power_to_battery_before_efficiency
            grid_power = remaining_pv + (load_power - pv_power + net_power)
            
        else:  # Load exceeds PV production
            deficit = abs(net_power)
            max_discharge = min(
                deficit,
                self.power_w,
                (self.soc - self.soc_min) * self.capacity_wh / dt_hours
            )
            battery_power = -max_discharge
            energy_removed = max_discharge * dt_hours / self.efficiency
            self.soc -= energy_removed / self.capacity_wh
            grid_power = -(deficit - max_discharge)
        
        self.soc = np.clip(self.soc, self.soc_min, self.soc_max)
        
        self.soc_history.append(self.soc * 100)
        self.charge_history.append(max(0, battery_power))
        self.discharge_history.append(max(0, -battery_power))
        self.grid_import_history.append(max(0, -grid_power))
        self.grid_export_history.append(max(0, grid_power))
        self.clipped_power_history.append(clipped_power)
        
        return {
            'soc': self.soc,
            'battery_power': battery_power,
            'grid_power': grid_power,
            'pv_to_load': min(pv_power, load_power),
            'pv_to_battery': max(0, battery_power),
            'battery_to_load': max(0, -battery_power),
            'grid_to_load': max(0, -grid_power),
            'pv_to_grid': max(0, grid_power),
            'cc_loss': (pv_to_cc - pv_to_batt) if net_power > 0 else 0,
            'clipped_power': clipped_power
        }

# ===========================
# Load Profile Generation
# ===========================

def generate_load_profile(times):
    """Generate load profile"""

    max_load_kw = 2.0 # maximum instantaneous load
    load_profile = []
    
    # Generate unscaled load profile
    for t in times:
        hour = t.hour + t.minute / 60
        load = SystemConfig.LOAD['base_load_kw']
        
        # morning ramp-up
        if 6 <= hour < 9:
            load += SystemConfig.LOAD['peak_morning_kw'] * np.sin((hour - 6) * np.pi / 3)
        # evening ramp-up
        elif 17 <= hour < 22:
            load += SystemConfig.LOAD['peak_evening_kw'] * np.sin((hour - 17) * np.pi / 5)
        # late night / early morning reduction
        elif hour < 6 or hour >= 22:
            load *= 0.5
        
        load = min(load, max_load_kw)
        load_profile.append(load * 1000)  # Convert kW to W
    
    load_profile = np.array(load_profile)
    
    # Calculate current daily energy for the first day
    one_day_indices = times[times.date == times[0].date]
    if len(one_day_indices) > 0:
        daily_load = load_profile[:len(one_day_indices)]
        daily_energy_kwh = daily_load.sum() * 0.25 / 1000  # Energy in kWh (0.25 h intervals)
        
        # Scale to achieve 6.11 kWh/day
        target_daily_energy_kwh = 6.11
        if daily_energy_kwh > 0:
            scale_factor = target_daily_energy_kwh / daily_energy_kwh
            load_profile *= scale_factor
    
    return load_profile

# ===========================
# Weather Scenario Generation
# ===========================

def generate_weather_scenarios(site, times):
    """Generate multiple weather scenarios"""
    clearsky = site.get_clearsky(times)
    scenarios = {}
    
    scenarios['Clear Sky'] = pd.DataFrame({
        'ghi': clearsky['ghi'],
        'dni': clearsky['dni'],
        'dhi': clearsky['dhi'],
        'temp_air': 25,
        'wind_speed': 1
    }, index=times)
    
    np.random.seed(42)
    cloud_factor = uniform_filter1d(np.random.uniform(0.3, 1.0, len(times)), size=20)
    scenarios['Partly Cloudy'] = pd.DataFrame({
        'ghi': clearsky['ghi'] * cloud_factor,
        'dni': clearsky['dni'] * cloud_factor * 0.8,
        'dhi': clearsky['dhi'] * (0.5 + 0.5 * cloud_factor),
        'temp_air': 22,
        'wind_speed': 3
    }, index=times)
    
    scenarios['Overcast'] = pd.DataFrame({
        'ghi': clearsky['ghi'] * 0.3,
        'dni': clearsky['dni'] * 0.1,
        'dhi': clearsky['dhi'] * 0.8,
        'temp_air': 18,
        'wind_speed': 2
    }, index=times)
    
    scenarios['Hot Clear Day'] = pd.DataFrame({
        'ghi': clearsky['ghi'],
        'dni': clearsky['dni'],
        'dhi': clearsky['dhi'],
        'temp_air': 40,
        'wind_speed': 0.5
    }, index=times)
    
    fog_factor = np.ones(len(times))
    for i, t in enumerate(times):
        hour = t.hour + t.minute / 60
        if hour < 12:
            fog_factor[i] = 0.2 + (hour / 12) * 0.8
    scenarios['Morning Fog'] = pd.DataFrame({
        'ghi': clearsky['ghi'] * fog_factor,
        'dni': clearsky['dni'] * fog_factor * 0.5,
        'dhi': clearsky['dhi'] * (0.5 + 0.5 * fog_factor),
        'temp_air': 20,
        'wind_speed': 1
    }, index=times)
    
    return scenarios

# ===========================
# Simulation Functions
# ===========================

def run_simulation(system, site, weather, scenario_name, times):
    """Run simulation for a single weather scenario"""
    mc = modelchain.ModelChain(
        system,
        site,
        dc_model='cec',
        aoi_model='physical',
        spectral_model='no_loss'
    )
    mc.run_model(weather)
    
    load_profile = generate_load_profile(times)
    
    battery_model = SimpleBatteryModel(SystemConfig.BATTERY)
    flows_history = []
    for pv_power, load_power in zip(mc.results.ac, load_profile):
        flows = battery_model.step(pv_power, load_power, dt_hours=0.25)
        flows_history.append(flows)
    
    results_df = pd.DataFrame(flows_history, index=times)
    results_df['pv_power'] = mc.results.ac.values
    results_df['load_power'] = load_profile
    results_df['soc'] = battery_model.soc_history
    
    daily_dc_energy = mc.results.dc['p_mp'].sum() / 4
    daily_ac_energy = mc.results.ac.sum() / 4
    peak_ac_power = mc.results.ac.max()
    num_days = (weather.index[-1] - weather.index[0]).days + 1
    capacity_factor = (daily_ac_energy / (SystemConfig.INVERTER['Paco'] * 24 * num_days)) * 100
    
    total_load_energy = load_profile.sum() / 4 / 1000
    grid_import_energy = np.array(battery_model.grid_import_history).sum() / 4 / 1000
    grid_export_energy = np.array(battery_model.grid_export_history).sum() / 4 / 1000
    cc_loss_energy = results_df['cc_loss'].sum() / 4 / 1000
    clipped_energy = results_df['clipped_power'].sum() / 4 / 1000
    self_consumption = ((daily_ac_energy / 1000) - grid_export_energy) / (daily_ac_energy / 1000) * 100 if daily_ac_energy > 0 else 0
    self_sufficiency = (total_load_energy - grid_import_energy) / total_load_energy * 100 if total_load_energy > 0 else 0
    
    return {
        'Scenario': scenario_name,
        'Daily DC Energy (kWh)': daily_dc_energy / 1000,
        'Daily AC Energy (kWh)': daily_ac_energy / 1000,
        'Peak AC Power (W)': peak_ac_power,
        'Capacity Factor (%)': capacity_factor,
        'Total Load Energy (kWh)': total_load_energy,
        'Grid Import Energy (kWh)': grid_import_energy,
        'Grid Export Energy (kWh)': grid_export_energy,
        'Charge Controller Loss (kWh)': cc_loss_energy,
        'Clipped Energy (kWh)': clipped_energy,
        'Self-Consumption (%)': self_consumption,
        'Self-Sufficiency (%)': self_sufficiency,
        'AC Results': mc.results.ac,
        'DC Results': mc.results.dc['p_mp'],
        'Weather': weather,
        'Results DF': results_df,
        'Battery Model': battery_model
    }

def run_all_simulations(system, site, scenarios, times):
    """Run simulations for all weather scenarios"""
    results = []
    print("=" * 70)
    print("SIMULATING PV SYSTEM UNDER VARYING CONDITIONS")
    print("=" * 70)
    
    for scenario_name, weather in scenarios.items():
        print(f"\nSimulating: {scenario_name}")
        result = run_simulation(system, site, weather, scenario_name, times)
        results.append(result)
        
        print(f"  Daily AC Energy: {result['Daily AC Energy (kWh)']:.2f} kWh")
        print(f"  Peak AC Power: {result['Peak AC Power (W)']:.1f} W")
        print(f"  Capacity Factor: {result['Capacity Factor (%)']:.1f}%")
        print(f"  Self-Consumption: {result['Self-Consumption (%)']:.1f}%")
        print(f"  Self-Sufficiency: {result['Self-Sufficiency (%)']:.1f}%")
        print(f"  Charge Controller Loss: {result['Charge Controller Loss (kWh)']:.2f} kWh")
        print(f"  Clipped Energy: {result['Clipped Energy (kWh)']:.2f} kWh")
    
    return results

# ===========================
# Analysis Functions
# ===========================

def print_comparison_summary(results):
    """Print summary comparison table"""
    print("\n" + "=" * 110)
    print("COMPARISON SUMMARY")
    print("=" * 110)
    print(f"{'Scenario':<20} {'Daily AC (kWh)':<15} {'Peak (W)':<12} {'Capacity (%)':<12} {'Self-Cons (%)':<15} {'Self-Suff (%)':<15} {'CC Loss (kWh)':<15} {'Clipped (kWh)':<15}")
    print("-" * 110)
    for r in results:
        print(f"{r['Scenario']:<20} {r['Daily AC Energy (kWh)']:<15.2f} "
              f"{r['Peak AC Power (W)']:<12.1f} {r['Capacity Factor (%)']:<12.1f} "
              f"{r['Self-Consumption (%)']:<15.1f} {r['Self-Sufficiency (%)']:<15.1f} "
              f"{r['Charge Controller Loss (kWh)']:<15.2f} {r['Clipped Energy (kWh)']:<15.2f}")
    print("=" * 110)

def print_system_metrics():
    """Print system configuration metrics"""
    print("\n" + "=" * 70)
    print("SYSTEM PERFORMANCE METRICS")
    print("=" * 70)
    print(f"Array Configuration:")
    print(f"  Modules per string:  {SystemConfig.MODULES_PER_STRING}")
    print(f"  Strings in parallel: {SystemConfig.STRINGS_IN_PARALLEL}")
    print(f"  Total modules:       {SystemConfig.MODULES_PER_STRING * SystemConfig.STRINGS_IN_PARALLEL}")
    
    dc_capacity = (SystemConfig.MODULE['STC'] * 
                   SystemConfig.MODULES_PER_STRING * 
                   SystemConfig.STRINGS_IN_PARALLEL)
    
    print(f"  DC array capacity:   {dc_capacity:.1f} W")
    print(f"  Inverter AC rating:  {SystemConfig.INVERTER['Paco']:.1f} W")
    print(f"  DC/AC ratio:         {dc_capacity / SystemConfig.INVERTER['Paco']:.2f}")
    print(f"  Battery Capacity:    {SystemConfig.BATTERY['capacity_kwh']:.1f} kWh")
    print(f"  Battery Power:       {SystemConfig.BATTERY['power_kw']:.1f} kW")
    print(f"  Charge Controller:   {SystemConfig.CHARGE_CONTROLLER['Name']}")
    print(f"    Rated Power:       {SystemConfig.CHARGE_CONTROLLER['P_rated']:.1f} W")
    print(f"    Efficiency:        {SystemConfig.CHARGE_CONTROLLER['Efficiency']*100:.1f}%")
    print(f"    Max Current:       {SystemConfig.CHARGE_CONTROLLER['I_max']:.1f} A")
    print(f"  PV Array Validation:")
    if pv_validation_result:
        print(f"    Vmp Total:         {pv_validation_result['Vmp_total (V)']:.2f} V")
        print(f"    Voc Total:         {pv_validation_result['Voc_total (V)']:.2f} V")
        print(f"    Imp Total:         {pv_validation_result['Imp_total (A)']:.2f} A")
        print(f"    Array Power:       {pv_validation_result['P_array (W)']:.2f} W")
        print(f"    Voltage Safe:      {pv_validation_result['Voltage OK']}")
        print(f"    Current Safe:      {pv_validation_result['Current OK']}")
        print(f"    Power Safe:        {pv_validation_result['Power OK']}")
        print(f"    Overall Safe:      {pv_validation_result['Overall Safe']}")
        print(f"    Will Clip:         {pv_validation_result['Will Clip']}")
    else:
        print(f"    Validation not performed")
    print("=" * 70)

def print_loss_analysis(results):
    """Print system loss analysis"""
    print("\n" + "=" * 70)
    print("SYSTEM LOSS ANALYSIS")
    print("=" * 70)
    
    for r in results:
        dc_energy = r['Daily DC Energy (kWh)']
        ac_energy = r['Daily AC Energy (kWh)']
        cc_loss = r['Charge Controller Loss (kWh)']
        clipped = r['Clipped Energy (kWh)']
        conversion_loss = dc_energy - ac_energy
        conversion_efficiency = (ac_energy / dc_energy * 100) if dc_energy > 0 else 0
        
        print(f"\n{r['Scenario']}:")
        print(f"  DC Energy:              {dc_energy:.2f} kWh")
        print(f"  Clipped Energy:         {clipped:.2f} kWh")
        print(f"  AC Energy:              {ac_energy:.2f} kWh")
        print(f"  Conversion Loss:        {conversion_loss:.2f} kWh ({100 - conversion_efficiency:.1f}%)")
        print(f"  Inverter Efficiency:    {conversion_efficiency:.1f}%")
        print(f"  Charge Controller Loss: {cc_loss:.2f} kWh")
    
    print("=" * 70)

# ===========================
# Plotting Functions
# ===========================

def plot_power_comparison(results):
    """Plot AC power output and load comparison"""
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    
    for r in results:
        day1 = r['Results DF'].loc['2024-06-21']
        axes[0].plot(day1.index, day1['pv_power'], label=f"{r['Scenario']} PV", linewidth=2)
    axes[0].plot(day1.index, day1['load_power'], label='Load', linewidth=2, color='red', linestyle='--')
    axes[0].set_ylabel('Power (W)', fontsize=12)
    axes[0].set_title('PV Production vs Load - First Day', fontsize=14, fontweight='bold')
    axes[0].legend(loc='upper right')
    axes[0].grid(True, alpha=0.3)
    
    for r in results:
        day1_weather = r['Weather'].loc['2024-06-21']
        axes[1].plot(day1_weather.index, day1_weather['ghi'], label=r['Scenario'], linewidth=2)
    axes[1].set_ylabel('GHI (W/m²)', fontsize=12)
    axes[1].set_title('Global Horizontal Irradiance', fontsize=14, fontweight='bold')
    axes[1].legend(loc='upper right')
    axes[1].grid(True, alpha=0.3)
    
    scenario_names = [r['Scenario'] for r in results]
    daily_energies = [r['Daily AC Energy (kWh)'] for r in results]
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(scenario_names)))
    bars = axes[2].bar(scenario_names, daily_energies, color=colors, edgecolor='black', linewidth=1.5)
    axes[2].set_ylabel('Daily AC Energy (kWh)', fontsize=12)
    axes[2].set_title('Daily Energy Production', fontsize=14, fontweight='bold')
    axes[2].tick_params(axis='x', rotation=15)
    axes[2].grid(True, alpha=0.3, axis='y')
    
    for bar in bars:
        height = bar.get_height()
        axes[2].text(bar.get_x() + bar.get_width()/2., height,
                     f'{height:.1f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('pv_load_comparison.png', dpi=150, bbox_inches='tight')
    print("\nPlot saved as 'pv_load_comparison.png'")

def plot_battery_operation(results):
    """Plot battery operation for first scenario"""
    fig, axes = plt.subplots(4, 1, figsize=(14, 12))
    
    r = results[0]
    day1 = r['Results DF'].loc['2024-06-21']
    
    axes[0].plot(day1.index, day1['soc'], linewidth=2.5, color='blue')
    axes[0].fill_between(day1.index, 0, day1['soc'], alpha=0.3, color='blue')
    axes[0].axhline(y=SystemConfig.BATTERY['soc_min'] * 100, color='r', linestyle='--', label='Min SOC')
    axes[0].axhline(y=SystemConfig.BATTERY['soc_max'] * 100, color='g', linestyle='--', label='Max SOC')
    axes[0].set_ylabel('State of Charge (%)', fontsize=12)
    axes[0].set_title(f'Battery SOC - {r["Scenario"]}', fontsize=14, fontweight='bold')
    axes[0].legend(loc='best')
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim(0, 105)
    
    axes[1].fill_between(day1.index, 0, day1['battery_power'],
                         where=(day1['battery_power'] >= 0),
                         label='Charging', alpha=0.6, color='green')
    axes[1].fill_between(day1.index, 0, day1['battery_power'],
                         where=(day1['battery_power'] < 0),
                         label='Discharging', alpha=0.6, color='orange')
    axes[1].set_ylabel('Battery Power (W)', fontsize=12)
    axes[1].set_title('Battery Charge/Discharge', fontsize=14, fontweight='bold')
    axes[1].legend(loc='best')
    axes[1].grid(True, alpha=0.3)
    axes[1].axhline(y=0, color='k', linewidth=1)
    
    axes[2].fill_between(day1.index, 0, day1['grid_power'],
                         where=(day1['grid_power'] >= 0),
                         label='Export to Grid', alpha=0.6, color='blue')
    axes[2].fill_between(day1.index, 0, day1['grid_power'],
                         where=(day1['grid_power'] < 0),
                         label='Import from Grid', alpha=0.6, color='red')
    axes[2].set_ylabel('Grid Power (W)', fontsize=12)
    axes[2].set_title('Grid Interaction', fontsize=14, fontweight='bold')
    axes[2].legend(loc='best')
    axes[2].grid(True, alpha=0.3)
    axes[2].axhline(y=0, color='k', linewidth=1)
    
    # New subplot for clipped power
    axes[3].fill_between(day1.index, 0, day1['clipped_power'], alpha=0.7, color='crimson', label='Clipped Power')
    axes[3].set_ylabel('Clipped Power (W)', fontsize=12)
    axes[3].set_xlabel('Time', fontsize=12)
    axes[3].set_title('Charge Controller Power Clipping', fontsize=14, fontweight='bold')
    axes[3].legend(loc='best')
    axes[3].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('battery_operation.png', dpi=150, bbox_inches='tight')
    print("Plot saved as 'battery_operation.png'")

def plot_inverter_efficiency(results):
    """Plot inverter DC-AC conversion performance"""
    plt.figure(figsize=(10, 7))
    
    for r in results:
        mc_ac = r['AC Results']
        mc_dc = r['DC Results']
        mask = (mc_dc > 10) & (mc_ac > 0)
        plt.scatter(mc_dc[mask], mc_ac[mask], s=10, alpha=0.5, label=r['Scenario'])
    
    dc_range = np.linspace(100, SystemConfig.INVERTER['Pdco'], 100)
    v_dc = np.full_like(dc_range, SystemConfig.INVERTER['Vdco'])
    ac_theoretical = inverter.sandia(v_dc, dc_range, SystemConfig.INVERTER)
    plt.plot(dc_range, ac_theoretical, 'k--', linewidth=2.5, label='Inverter Model')
    
    efficiency = (ac_theoretical / dc_range) * 100
    efficiency = np.nan_to_num(efficiency, nan=0.0)
    ax_main = plt.gca()
    ax_eff = ax_main.twinx()
    ax_eff.plot(dc_range, efficiency, 'r:', linewidth=2, label='Efficiency')
    ax_eff.set_ylabel('Efficiency (%)', fontsize=12, color='r')
    ax_eff.tick_params(axis='y', labelcolor='r')
    ax_eff.set_ylim(0, 100)
    
    plt.xlabel('DC Power Input (W)', fontsize=12)
    ax_main.set_ylabel('AC Power Output (W)', fontsize=12)
    plt.title('Inverter DC–AC Conversion', fontsize=14, fontweight='bold')
    
    lines1, labels1 = ax_main.get_legend_handles_labels()
    lines2, labels2 = ax_eff.get_legend_handles_labels()
    ax_main.legend(lines1 + lines2, labels1 + labels2, loc='lower right')
    
    ax_main.grid(True, alpha=0.3)
    ax_main.set_xlim(left=0)
    ax_main.set_ylim(bottom=0)
    plt.tight_layout()
    plt.savefig('inverter_efficiency.png', dpi=150, bbox_inches='tight')
    print("Plot saved as 'inverter_efficiency.png'")

def plot_temperature_effect(results):
    """Plot temperature effect on PV output"""
    temp_params = temperature.TEMPERATURE_MODEL_PARAMETERS['sapm']['open_rack_glass_glass']
    plt.figure(figsize=(10, 7))
    
    for r in results:
        temp_model = temperature.sapm_cell(
            poa_global=r['Weather']['ghi'],
            temp_air=r['Weather']['temp_air'],
            wind_speed=r['Weather']['wind_speed'],
            **temp_params
        )
        plt.scatter(temp_model, r['AC Results'], s=10, alpha=0.6, label=r['Scenario'])
    
    plt.xlabel('Cell Temperature (°C)', fontsize=12)
    plt.ylabel('AC Power (W)', fontsize=12)
    plt.title('Temperature Effect on PV Output', fontsize=14, fontweight='bold')
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('temperature_effect.png', dpi=150, bbox_inches='tight')
    print("Plot saved as 'temperature_effect.png'")

def plot_performance_ratio(results):
    """Plot instantaneous performance ratio"""
    plt.figure(figsize=(10, 7))
    
    array_capacity_kw = (SystemConfig.MODULE['STC'] * 
                         SystemConfig.MODULES_PER_STRING * 
                         SystemConfig.STRINGS_IN_PARALLEL) / 1000
    
    for r in results:
        poa_irrad = r['Weather']['ghi']
        expected_power = array_capacity_kw * 1000 * (poa_irrad / 1000)
        pr = (r['AC Results'] / expected_power) * 100
        pr = pr.replace([np.inf, -np.inf], np.nan)
        day1_pr = pr.loc['2024-06-21']
        plt.plot(day1_pr.index, day1_pr, label=r['Scenario'], linewidth=1.8)
    
    plt.xlabel('Time', fontsize=12)
    plt.ylabel('Performance Ratio (%)', fontsize=12)
    plt.title('Performance Ratio - First Day', fontsize=14, fontweight='bold')
    plt.legend(loc='best')
    plt.grid(alpha=0.3)
    plt.ylim(0, 100)
    plt.tight_layout()
    plt.savefig('performance_ratio.png', dpi=150, bbox_inches='tight')
    print("Plot saved as 'performance_ratio.png'")

def plot_cumulative_energy(results):
    """Plot cumulative energy generation"""
    plt.figure(figsize=(10, 7))
    
    for r in results:
        cumulative_energy = (r['AC Results'] / 4).cumsum() / 1000
        plt.plot(cumulative_energy.index, cumulative_energy.values, label=r['Scenario'], linewidth=2)
    
    plt.xlabel('Time', fontsize=12)
    plt.ylabel('Cumulative Energy (kWh)', fontsize=12)
    plt.title('Cumulative Energy Generation (3 Days)', fontsize=14, fontweight='bold')
    plt.legend(loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('cumulative_energy.png', dpi=150, bbox_inches='tight')
    print("Plot saved as 'cumulative_energy.png'")

def generate_all_plots(results):
    """Generate all visualization plots"""
    plot_power_comparison(results)
    plot_battery_operation(results)
    plot_inverter_efficiency(results)
    plot_temperature_effect(results)
    plot_performance_ratio(results)
    plot_cumulative_energy(results)
    plt.show()

# ===========================
# Main Execution
# ===========================

def main():
    """Main execution function"""
    site = create_location()
    system = create_pv_system()
    times = pd.date_range(
        SystemConfig.START_DATE, 
        SystemConfig.END_DATE, 
        freq=SystemConfig.FREQ, 
        tz=SystemConfig.TZ
    )
    
    scenarios = generate_weather_scenarios(site, times)
    results = run_all_simulations(system, site, scenarios, times)
    
    print_comparison_summary(results)
    print_system_metrics()
    print_loss_analysis(results)
    
    generate_all_plots(results)
    
    print("\n" + "=" * 70)
    print("SIMULATION COMPLETE")
    print("=" * 70)

if __name__ == "__main__":
    main()
