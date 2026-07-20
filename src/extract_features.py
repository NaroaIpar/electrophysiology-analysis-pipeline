import numpy as np
import matplotlib.pyplot as plt
import matplotlib.transforms as transforms
import pandas as pd
from pathlib import Path
import ast
import os

# Import our new I/O module and configuration!
import config
from src.data_io import save_data, load_data, save_abf_plot_in_outputs


# Open pCLAMP abf files
import pyabf
# Scipy
import scipy
from scipy import signal
from scipy.signal import find_peaks
from scipy.optimize import curve_fit
from scipy.signal import butter, filtfilt, iirnotch
from scipy.stats import linregress

# eFel library
import efel
import efel.api
# ipfx library
# IPFX reorganizó estos módulos recientemente
from ipfx.feature_extractor import SpikeFeatureExtractor, SpikeTrainFeatureExtractor


rheobase_factor = 1


# Mapping which pyabf attribute corresponds to the physical signal
# logic: 'V' (Voltage) and 'I' (Current)
SIGNAL_SOURCE_MAP = {
    "VmREC": {
        "voltage": "sweepC",  # Recorded Membrane Potential
        "current": "sweepY"   # Command Current (usually 0)
    },
    "BasalCurrentDepStep": {
        "voltage": "sweepC",  # Recorded Voltage response
        "current": "sweepY"   # Command Step Current
    },
    "k-currents": {
        "voltage": "sweepC",  # Command Voltage (Steps)
        "current": "sweepY"   # Recorded Ionic Current
    },
    "k-currents OUTWARD": {
        "voltage": "sweepC",  # Command Voltage
        "current": "sweepY"   # Recorded Na+/K+ currents
    },
    "APrheobase": {
        "voltage": "sweepY",  # Recorded Spikes
        "current": "sweepC"   # Command current ramps/steps
    },
    "IORelationship": {
        "voltage": "sweepY",  # Recorded Firing
        "current": "sweepC"   # Command current
    }
}


def get_signals_automated(abf):
    """
    Final robust version using channel indices to avoid attribute errors.
    Works for both V-Clamp and I-Clamp by checking ADC and DAC units.
    """
    v_signal, c_signal = None, None
    v_unit, c_unit = "Unknown", "Unknown"

    # 1. Identify sweepY (The Recorded ADC Signal)
    try:
        y_unit_label = abf.adcUnits[abf.sweepChannel]
    except (IndexError, AttributeError) as e:
        raise ValueError(
            f"❌ Error: Could not read signal channel data from ABF file '{abf.abfID}'. "
            "The file may be corrupted or use an unsupported channel layout."
        ) from e

    if 'V' in y_unit_label:
        v_signal, v_unit = abf.sweepY, y_unit_label
    elif 'A' in y_unit_label:
        c_signal, c_unit = abf.sweepY, y_unit_label

    # 2. Identify sweepC (The Command DAC Signal)
    # Most ABFs have the command in dacUnits[0]
    if hasattr(abf, 'dacUnits') and len(abf.dacUnits) > 0:
        c_unit_label = abf.dacUnits[0]
        if 'V' in c_unit_label:
            v_signal, v_unit = abf.sweepC, c_unit_label
        elif 'A' in c_unit_label:
            c_signal, c_unit = abf.sweepC, c_unit_label

    # 3. Final Verification & Logging
    if v_signal is None or c_signal is None:
        print(f"DEBUG: ADC Units: {abf.adcUnits} | DAC Units: {abf.dacUnits}")
        raise ValueError(f"Could not map both V and I for {abf.abfID}")

    # print(f" Mapping Complete: Voltage ({v_unit}), Current ({c_unit})")
    return v_signal, c_signal, v_unit, c_unit

##########################################
########### MAIN FUNCTIONS ###############
##########################################

def create_database_df(base_path_str, plot_it = False, save_plot = False):
    base_path = Path(base_path_str)
    all_cells_list = []
    
    # 1. Use the actual biological names!
    groups = ['Control', 'Pathological']
    stats = {g: {'success': 0, 'total': 0, 'discarded': 0} for g in groups}

    for group in groups:
        group_path = base_path / group
        if not group_path.exists(): 
            print(f"⚠️ Warning: Directory not found -> {group_path}")
            continue

        cell_folders = [f for f in group_path.iterdir() if f.is_dir()]
        stats[group]['total'] = len(cell_folders)
        
        for cell_path in cell_folders:
            try:
                print(f"⚙️ Processing {group}: {cell_path.name}...")
                cell_data = preprocess_cell_data(cell_path = cell_path, plot_it = plot_it, save_plot=save_plot)
                flattened_row = flatten_cell_results(cell_path.name, cell_data)
                
                # Automatically assign the biological target based on the folder name!
                flattened_row['Phenotype'] = group
                flattened_row['Target'] = 0 if group == 'Control' else 1
                
                all_cells_list.append(flattened_row)
                stats[group]['success'] += 1
                
            except Exception as e:
                print(f"❌ CRITICAL ERROR in cell {cell_path.name}: {e}")
                stats[group]['discarded'] += 1
                continue 

    # 2. Convert to DataFrame
    df = pd.DataFrame(all_cells_list)
    
    # Reporte detallado
    print("\n" + "═"*60)
    print(f" FINAL QUALITY SUMMARY (DATASET: {base_path.name})")
    print("═"*60)
    for group in groups:
        s, t, d = stats[group]['success'], stats[group]['total'], stats[group]['discarded']
        print(f"🔹 {group:<13}: {s:02d} valid / {d:02d} discarded (Total: {t:02d})")
    print("─"*60)
    print(f" TOTAL FOR PCA: {len(df)} cells integrated.")
    print("═"*60 + "\n")
    
    return df

def safe_round(val):
    """Redondea a 3 decimales si el valor existe."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    return round(float(val), 3)

def flatten_cell_results(cell_id, data):

    # 1: GroupB (Kainic), -1: GroupA (Control)
    is_patho = 1 if data.get('is_pathological') else 0
    
    row = {
        'Cell_ID': cell_id,
        'Target': is_patho,
        'Phenotype': 'Pathological' if is_patho == 1 else 'Control'
    }

    # 1. Propiedades Pasivas
    for key in ['RMP', 'R_in', 'C_in']:
        vals = data.get(key)
        if vals and isinstance(vals, (list, np.ndarray)):
            row[f'{key}_mean'] = safe_round(np.mean(vals))
        else:
            row[f'{key}_mean'] = None

    # 2. Actividad Sináptica
    for syn_type in ['Excitatory_synaptic_activity', 'Inhibitory_synaptic_activity']:
        syn_data = data.get(syn_type)
        prefix = 'EPSC' if 'Excitatory' in syn_type else 'IPSC'
        if isinstance(syn_data, dict):
            row[f'{prefix}_freq'] = safe_round(syn_data.get('frequency', 0))
            row[f'{prefix}_amp_mean'] = safe_round(syn_data.get('avg_amp', 0))

    # 3. AP Metrics (Rheobase corregida x2)
    ap = data.get('AP_metrics')
    if ap:
        row['Rheobase_xfactor'] = safe_round(ap.get('rheobase', 0) * rheobase_factor) if ap.get('rheobase') else None
        row['AP_Threshold'] = safe_round(ap.get('onset'))
        row['Membrane_Depol'] = safe_round(ap.get('membrane_depol'))
        row['AP_Amplitude'] = safe_round(ap.get('amplitude'))
        row['AP_AHP'] = safe_round(ap.get('ahp_depth'))
        row['AP_HalfWidth'] = safe_round(ap.get('width'))

    # 4. Series para PCA (Firing Rate, Corrientes Iónicas e Ih)
    # Mantenemos los NaNs para que el imputador los gestione luego
    prefixes_keys = [('FR', 'Firing_rate'), ('K', 'K_currents'),  ('Na', 'Na_currents'),('Ih', 'Hyperpolarizaton_activated_currents')]
    for prefix, key in prefixes_keys:
        vals = data.get(key)
        if isinstance(vals, (list, np.ndarray)):
            for i, v in enumerate(vals):
                row[f'{prefix}_Sweep_{i:02d}'] = safe_round(v)

    return row


def preprocess_cell_data(cell_path, plot_it=False, save_plot = False):
    # 1. Check if the directory actually exists
    if not cell_path.exists() or not cell_path.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {cell_path}")

    # 2. Grab the files
    abf_files = sorted(cell_path.glob("**/*.abf"))
    
    # 3. Check if there are actually any .abf files inside!
    if len(abf_files) == 0:
        raise FileNotFoundError(f"No .abf files found inside {cell_path.name}")
    
    # Initialize with null values to ensure the row is not empty
    cell_features = {
        'RMP': None, 'R_in': None, 'C_in': None,
        'Excitatory_synaptic_activity': None, 'K_currents': None,
        'Hyperpolarizaton_activated_currents': None, 'Na_currents': None,
        'AP_metrics': None, 'Firing_rate': None,
        'Inhibitory_synaptic_activity': None,
        # 4. UPDATED: Use the professional biological naming!
        'is_pathological': "Pathological" in str(cell_path) 
    }

    excitatory_visited = False
    vmrec_visited = False

    for file_path in abf_files:
        # 5. Optional extra safety: Check if the specific file exists 
        # (in case it was deleted by another program while the loop was running)
        if not file_path.exists():
            print(f"⚠️ Warning: File vanished before processing: {file_path.name}")
            continue
            
        try:
            import config
            try:
                abf = pyabf.ABF(file_path)
            except Exception as abf_err:
                print(
                    f"⚠️ Warning: Could not read '{file_path.name}' — the file may be corrupted "
                    f"or in an unsupported format. Skipping. (Detail: {abf_err})"
                )
                continue

            # Debugging for unknown protocols
            if abf.protocol not in config.TARGET_PROTOCOLS:
                print(f" --- ⚠️ Unknown protocol in {cell_path.name}: '{abf.protocol}'")
            
            neuron_features = preprocess_neuron_data(
                cell_path=cell_path, abf = abf, excitatory_visited = excitatory_visited, vmrec_visited = vmrec_visited, 
                current_rmp=cell_features['RMP'], plot_it=plot_it, save_plot = save_plot
            )

            for key, value in neuron_features.items():
                if value is not None:
                    cell_features[key] = value

            if abf.protocol == "BasalCurrentDepStep": excitatory_visited = True
            if abf.protocol == "VmREC": vmrec_visited = True
            
        except Exception as e:
            print(f"❌ Error reading {file_path.name}: {e}")

    return cell_features


def preprocess_neuron_data(cell_path, abf, excitatory_visited, vmrec_visited, current_rmp=None, plot_it=False, save_plot = False):    
    """
    Loads a raw .abf file and extracts standard electrophysiological features 
    according to the thesis WP2 requirements.
    """
    if plot_it: 
        print(f"Processing: {abf.abfID} | Protocol: {abf.protocol} | Sweeps: {abf.sweepCount} | Units: {abf.adcUnits}")
        print(f"Plotting Raw Data: {abf.abfID} | Protocol: {abf.protocol}")
        fig = plot_abf(abf)
        display(fig)
    if save_plot:
        path = save_abf_plot_in_outputs(plot_abf(abf), cell_path, abf)

    neuron_features = {}
    cursors_list = get_automatic_cursors(abf)
    if plot_it: 
        print(f"Generating Focused Analysis Plot: {abf.abfID}")
        fig = plot_cursor_for_analysis(abf, cursors_list)
        display(fig)
    if save_plot: 
        path = save_abf_plot_in_outputs(plot_cursor_for_analysis(abf, cursors_list), cell_path, abf, extra = "_cursor_lists")


    if abf.protocol == "VmREC" and not vmrec_visited:
        neuron_features['RMP'] = calculate_resting_membrane_potential(abf, cursors_list)
    
    if abf.protocol == "BasalCurrentDepStep":
        if not excitatory_visited:
            # Likely the first file: Excitatory / Passive Properties
            neuron_features['R_in'] = calculate_input_resistance(abf, cursors_list, current_rmp)
            neuron_features['C_in'] = calculate_capacitance(abf, cursors_list)
            neuron_features['Excitatory_synaptic_activity'] = calculate_excitatory_synaptic_activity(abf, cursors_list, plot_it, save_plot, cell_path)
        else:
            # Likely the subsequent file: Inhibitory
            neuron_features["Inhibitory_synaptic_activity"] = calculate_inhibitory_synaptic_activity(abf, cursors_list, plot_it, save_plot, cell_path)


    if abf.protocol == "k-currents":
        neuron_features['K_currents'] = calculate_potassium_currents(abf, cursors_list)
        neuron_features['Hyperpolarizaton_activated_currents'] = calculate_hyperpolarization_activated_currents(abf, cursors_list)

    if abf.protocol == "k-currents OUTWARD":
        neuron_features['Na_currents'] = calculate_sodium_currents(abf, cursors_list)

    
    if abf.protocol == "APrheobase" or abf.protocol == "APrheobase - Copy":
            # Usamos el RMP calculado previamente si está disponible
            # Bio-relevancia: El umbral relativo al RMP real evita errores por deriva
            # rmp_val = np.mean(current_rmp) if current_rmp is not None else -70.0
            if current_rmp is not None:
                rmp_val = np.mean(current_rmp) 
            else:
                rmp_val = -70.0
                print("Warning! Resting Membrane Potential not found, -70 picked as RMP")

            neuron_features['AP_metrics'] = calculate_action_potential_metrics(
                abf, cursors_list, rmp_real=rmp_val
            )

    if abf.protocol == "IORelationship" or abf.protocol == "IORelationship-with megative CS":
        neuron_features['Firing_rate'] = calculate_firing_rate(abf, cursors_list)

    if plot_it: print("Neuron features at the moment: ", neuron_features)

    return neuron_features

##########################################
########### GETTING PROPERTIES ###########
##########################################


def calculate_resting_membrane_potential(abf, cursors_list):
    """
    Calcula el RMP promediando el voltaje en un rango definido.
    Bio-relevancia: Establece la línea base de excitabilidad neuronal.
    """
    rmp_per_sweep = []

    for sweep in abf.sweepList:
        rmp_for_this_sweep = calculate_resting_membrane_potential_for_this_sweep(abf, cursors_list, sweep)
        rmp_per_sweep.append(rmp_for_this_sweep)

    return rmp_per_sweep



def calculate_resting_membrane_potential_for_this_sweep(abf, cursors_list, sweep):

    abf.setSweep(sweep, channel=config.VOLTAGE_CHANNEL)
    
    # Convertir cursores (asumiendo que están en puntos de muestreo/indices)
    # Es vital asegurar que son enteros para el slicing de arrays
    start_idx = int(cursors_list[0])
    end_idx = int(cursors_list[1])

    # Automatic signal assignment
    v_trace, _, _, _ = get_signals_automated(abf)
    
    # Selección del segmento de interés
    v_segment = v_trace[start_idx:end_idx]
    
    # np.mean es preferible por convención en análisis de señales
    rmp_for_this_sweep = np.mean(v_segment)

    return rmp_for_this_sweep


#-------------------------------------------
def calculate_input_resistance(abf, cursors_list, current_rmp):
    ir = []
    for sweep in abf.sweepList:
        ir_for_this_sweep = calculate_input_resistance_for_this_sweep(abf, cursors_list, sweep, current_rmp)
        ir.append(ir_for_this_sweep)
    return ir


def debug_rin_possibilities(abf, cursors_list, sweep_index, v_delta=5):
    """
    Función de diagnóstico para el WP2: T2.1 y T2.3
    Explora diferentes canales y fuentes (sweepY vs sweepC) para localizar la corriente.
    """
    if isinstance(sweep_index, (list, np.ndarray)):
        sweep_index = int(sweep_index[0])
    
    print(f"\n{'='*60}")
    print(f"DEBUGGING SWEEP {sweep_index:02d} - BUSCANDO Ri ~= 262.70 mOhm - Unit: {abf.adcUnits}")
    print(f"{'='*60}")

    # Iteramos por todos los canales ADC disponibles en el archivo ABF
    for ch in abf.channelList:
        abf.setSweep(sweep_index, channel=ch)

        # Automatic signal assignment
        y_trace, c_trace, y_unit, c_unit = get_signals_automated(abf)
        
        y_scale = 1000.0 if 'nA' in y_unit else 1.0
        c_scale = 1000.0 if 'nA' in c_unit else 1.0

        def calculate_delta(trace, scale):
            base = np.mean(trace[int(cursors_list[0]):int(cursors_list[1])])
            dur = int(cursors_list[4] - cursors_list[3])
            steady = np.mean(trace[int(cursors_list[4] - (dur * 0.3)):int(cursors_list[4])])
            return abs(steady - base) * scale

        dI_y = calculate_delta(y_trace, y_scale)
        dI_c = calculate_delta(c_trace, c_scale)

        # Cálculo de Rin para ambas fuentes
        rin_y = (abs(v_delta) / dI_y * 1000) if dI_y > 0.1 else float('inf')
        rin_c = (abs(v_delta) / dI_c * 1000) if dI_c > 0.1 else float('inf')

        print(f"CANAL {ch} ({y_unit}):")
        print(f"  > SOURCE sweepY | DeltaI: {dI_y:7.2f} pA | Rin: {rin_y:9.2f} MOhm")
        print(f"  > SOURCE sweepC | DeltaI: {dI_c:7.2f} pA | Rin: {rin_c:9.2f} MOhm")
    
    print(f"{'='*60}\n")


def calculate_input_resistance_for_this_sweep(abf, cursors_list, sweep, current_rmp):
    abf.setSweep(sweep)
    
    # Automatic signal assignment (Voltage/Current)
    v_signal, c_trace, v_unit, c_unit = get_signals_automated(abf)

    # 1. Define Delta V (Standardized to 5mV at Achucarro lab)
    v_delta = abs(v_signal.max() - v_signal.min())  # mV
    
    # Use a tolerance check for floating-point safety
    if not (4.8 < v_delta < 5.2):
        print(f"WARNING: V_delta is {v_delta:.2f}mV, expected ~5mV")
    
    # 2. Define the steady-state window (last 50ms of the pulse)
    end_idx = int(cursors_list[3]) # End of the pulse
    window_size_ms = 50
    start_ss_idx = end_idx - int(window_size_ms * abf.dataPointsPerMs)
    
    # 3. Calculate average steady-state current (Iss)
    # Mean of the window filters out high-frequency noise
    i_steady_state = np.mean(c_trace[start_ss_idx:end_idx])
    
    # 4. Calculate baseline current (before the pulse)
    # Accounts for any holding current or baseline drift
    baseline_end = int(cursors_list[2]) # Start of the pulse
    baseline_start = baseline_end - int(20 * abf.dataPointsPerMs)
    i_baseline = np.mean(c_trace[baseline_start:baseline_end])
    
    # 5. Delta I calculation
    c_step = i_steady_state - i_baseline 
    
    # 6. Final Rin calculation (Avoid division by zero)
    ir_for_this_sweep = 0
    if abs(c_step) > 1e-9: 
        # (mV / pA) yields GOhm. Multiplying by 1000 converts to MOhm.
        ir_for_this_sweep = abs(v_delta / c_step) * 1000
    
    return ir_for_this_sweep

#-------------------------------------------
def calculate_capacitance(abf, cursors_list):
    cm_list = []
    v_delta_v = 0.005  # 5mV expresados en Voltios para que pC/V = pF
    
    # Definimos una ventana de integración corta (ej. 15ms)
    # Bio-relevancia: El transitorio de carga termina mucho antes que el pulso
    integration_window_ms = 15 
    points_to_integrate = int(integration_window_ms * abf.dataPointsPerMs)

    for sweep in abf.sweepList:
        abf.setSweep(sweep)
        v_signal, c_trace, v_unit, c_unit = get_signals_automated(abf)
        
        dt = 1 / abf.sampleRate # Segundos
        
        # 1. Calculamos Iss al final del pulso (donde es estable)
        # Usamos los últimos 50ms antes de C4
        end_idx = cursors_list[3]
        start_ss_idx = end_idx - int(50 * abf.dataPointsPerMs)
        i_steady_state = np.mean(c_trace[start_ss_idx:end_idx])
        
        # 2. Definimos el inicio del transitorio (C3)
        start_idx = cursors_list[2]
        
        # 3. Solo integramos los primeros 'points_to_integrate'
        # Esto evita sumar ruido de la fase estable del pulso
        transient_segment = c_trace[start_idx : start_idx + points_to_integrate]
        
        # 4. Restamos Iss y aplicamos la integral (Regla del trapecio)
        pure_cap_current = transient_segment - i_steady_state
        q_charge = np.trapezoid(pure_cap_current, dx=dt)
        
        # Force the array to be floats so Pylance knows it's math-safe
        q_charge = q_charge.astype(float) 

        # 5. Cm = Q / V
        # If v_delta_v is a single number, ensure it's a float
        cm = abs(q_charge / float(v_delta_v))
        cm_list.append(cm)

    return cm_list


#-------------------------------------------


def calculate_excitatory_synaptic_activity(abf, cursors_list, plot_it, save_plot, cell_path):

    fs = int(abf.dataPointsPerMs * 1000)
    all_peaks = []
    total_duration_sec = 0

    for sweep in abf.sweepList:
        # Pre-procesamiento para eliminar ruido (WP2)
        filtered_signal = pre_processing(abf = abf, fs = fs, sweep = sweep, plot_it = plot_it, save_plot = save_plot, cell_path=cell_path)
        
        # Detección de picos con filtros biológicos
        peak_amplitudes = analyze_synaptic_events(abf, filtered_signal)
        all_peaks.extend(peak_amplitudes)
        
        # Frecuencia de eventos = número de picos / duración de la traza en segundos
        if filtered_signal is None:
            raise ValueError("The filtered_signal is None. Cannot calculate sweep duration.")

        # Pylance now knows filtered_signal is NOT None here
        sweep_duration = len(filtered_signal) / fs 

        total_duration_sec += sweep_duration

    # Frecuencia global promediada
    event_frequency = len(all_peaks) / total_duration_sec
    
    esa = {
        "frequency": event_frequency, 
        "amplitude": all_peaks,
        "avg_amp": np.mean(all_peaks) if all_peaks else 0
    }
    
    return esa


def calculate_sodium_currents(abf, cursors_list):
    na_currents = []
    # Usamos c3 (inicio del pulso) y definimos una ventana corta (ej. 10ms)
    # porque el sodio es muy rápido.
    start_idx = cursors_list[2] # c3
    end_idx = start_idx + int(10 * abf.dataPointsPerMs) # 10ms después del inicio

    for sweep in abf.sweepList:
        abf.setSweep(sweep)
        v_signal, current_signal, v_unit, c_unit = get_signals_automated(abf)
        
        # El pico de Sodio es hacia ABAJO (entrada de carga positiva)
        # Restamos el basal (c2) para que sea corriente neta
        basal = np.mean(current_signal[cursors_list[1]:cursors_list[2]])
        peak_na = np.min(current_signal[start_idx:end_idx]) - basal
        
        na_currents.append(peak_na)
    return na_currents

def calculate_potassium_currents(abf, cursors_list):
    k_currents = []
    _, c2, _, c4, _ = cursors_list
    ms = abf.dataPointsPerMs

    for sweep in abf.sweepList:
        abf.setSweep(sweep)
        v_signal, current_signal, v_unit, c_unit = get_signals_automated(abf)

        # Ventana de 5ms para promediar
        window = int(5 * ms)
        
        # 1. Nivel basal (c2)
        basal_level = np.mean(current_signal[c2 - window : c2])

        # 2. Steady state (c4)
        steady_state_level = np.mean(current_signal[c4 : c4 + window])

        # 3. Corriente neta (SIN FACTOR xfactor)
        net_current = steady_state_level - basal_level
        
        k_currents.append(net_current)

    return k_currents

def calculate_hyperpolarization_activated_currents(abf, cursors_list):
    # c3: Inicio del pulso (tras el transitorio capacitivo)
    # c4: Final del pulso (Steady state)
    idx_inicio = cursors_list[2] + int(10 * abf.dataPointsPerMs) # +10ms para evitar el pico
    idx_final = cursors_list[3] - int(5 * abf.dataPointsPerMs)

    h_currents = []
    for sweep in abf.sweepList:
        abf.setSweep(sweep)
        # Ih = Corriente al final - Corriente al principio
        val_h = np.mean(abf.sweepY[idx_final-50:idx_final]) - np.mean(abf.sweepY[idx_inicio:idx_inicio+50])
        h_currents.append(val_h)
    return h_currents


def calculate_action_potential_metrics(abf, cursors_list, rmp_real=None):
    """
    Extracción de métricas de AP con IPFX (WP2).
    Corrige error de ejes y filtra ruidos para validar la Rheobase real (80 pA).
    """

    # 1. Configuración: Pasamos cursores a segundos
    start_s = cursors_list[2] / (abf.dataPointsPerMs * 1000)
    end_s = cursors_list[3] / (abf.dataPointsPerMs * 1000)
    
    # Filtro de 2.0 kHz para evitar error de Nyquist (Tarea T2.2)
    ext = SpikeFeatureExtractor(start=start_s, end=end_s, filter=2.0, dv_cutoff=20.0)
    
    ap_results = {
        'rheobase': None, 'onset': None, 'membrane_depol': None,
        'amplitude': None, 'ahp_depth': None, 'width': None
    }

    for sweep_idx in abf.sweepList:
        abf.setSweep(sweep_idx)
        
        t = abf.sweepX  # X es TIEMPO en segundos
        v, i_signal, v_unit, i_unit = get_signals_automated(abf)
        
        try:
            # Procesamos la detección con ipfx
            spikes_df = ext.process(t, v, i_signal)
        except:
            continue
        
        if not spikes_df.empty:
            # --- FILTRO BIOLÓGICO: UN AP REAL CRUZA LOS 0 mV ---
            # Esto obligará al código a ignorar los ruidos de 13 pA y saltar al sweep de 80 pA.
            if spikes_df.iloc[0]['peak_v'] > 0: 
                first_ap = spikes_df.iloc[0]
                
                # Conversión de corriente: nA a pA (0.08 -> 80 pA)
                current_step = np.mean(i_signal[cursors_list[2]:cursors_list[3]])
                ap_results['rheobase'] = abs(current_step * 1000) 

                # Métricas de voltaje usando el RMP de la VmREC que ya hemos pasado
                ap_results['onset'] = first_ap['threshold_v']
                ap_results['membrane_depol'] = abs(ap_results['onset'] - rmp_real)
                
                ap_results['amplitude'] = first_ap['peak_v'] - first_ap['threshold_v']
                ap_results['ahp_depth'] = abs(first_ap['fast_trough_v'] - first_ap['threshold_v'])
                ap_results['width'] = first_ap['width'] * 1000 # a ms

    return ap_results


def calculate_firing_rate(abf, cursors_list):
    firing_rates = []
    ms = abf.dataPointsPerMs
    
    # Cursores 3 y 4 delimitan exactamente el inicio y fin del pulso de corriente
    s_start = float(cursors_list[2] / ms) 
    s_end = float(cursors_list[3] / ms)
    
    # Ajustamos un umbral seguro para evitar ruido, pero lo suficientemente bajo
    # para capturar spikes atenuados en los últimos sweeps
    efel.api.set_setting('Threshold', -20.0) 

    # Recorremos TODOS los sweeps
    for sweep_idx in abf.sweepList:
        abf.setSweep(sweep_idx, channel=0)
        v_signal, current_signal, v_unit, c_unit = get_signals_automated(abf)
        
        trace = {
            'T': abf.sweepX * 1000, 
            'V': v_signal,
            'stim_start': [s_start],
            'stim_end': [s_end]
        }
        
        # Le pedimos EXCLUSIVAMENTE a eFEL que cuente los picos durante el estímulo.
        # Al no pedir 'AP_amplitude', eFEL no fallará si la neurona dispara súper rápido.
        try:
            feature_values = efel.get_feature_values(
                traces=[trace],
                feature_names=['Spikecount'],
                raise_warnings=False
            )
            
            # Extraemos el valor del conteo de forma segura
            if feature_values and feature_values[0] is not None and 'Spikecount' in feature_values[0]:
                # eFEL devuelve una lista, cogemos el primer elemento (el conteo total)
                spike_count = int(feature_values[0]['Spikecount'][0])
                firing_rates.append(spike_count)
            else:
                firing_rates.append(0)
                
        except Exception as e:
            print(f"Error contando spikes en sweep {sweep_idx}: {e}")
            firing_rates.append(0)
            
    return firing_rates



def calculate_inhibitory_synaptic_activity(abf, cursors_list, plot_it, save_plot, cell_path):
    """
    Calcula sIPSCs con alta selectividad. 
    Busca eventos de gran amplitud y baja frecuencia.
    """
    fs = int(abf.dataPointsPerMs * 1000)
    all_peaks_amplitudes = [] 
    total_duration_sec = 0

    for sweep in abf.sweepList:
        filtered_signal = pre_processing(abf = abf, fs = fs, sweep = sweep, plot_it = plot_it, save_plot = save_plot, cell_path=cell_path)
        if filtered_signal is None:
            raise ValueError("The filtered_signal is None. Cannot calculate sweep duration.")
        
        sweep_peaks = sweep_peaks = analyze_ipsc_events(abf, filtered_signal)
        all_peaks_amplitudes.extend(sweep_peaks)
        
            
        total_duration_sec += len(filtered_signal) / fs

    event_frequency = len(all_peaks_amplitudes) / total_duration_sec
    avg_amp = np.mean(all_peaks_amplitudes) if all_peaks_amplitudes else 0

    return {"frequency": event_frequency, "amplitude": all_peaks_amplitudes, "avg_amp": avg_amp}

def analyze_ipsc_events(abf, signal_filtered):
    """
    Analyzes sIPSCs using a hybrid threshold (Biological minimums + Adaptive noise scaling).
    """
    ms_points = abf.dataPointsPerMs

    # 1. Calculate the adaptive noise floor
    baseline_pts = int(100 * ms_points)
    noise_std = np.std(signal_filtered[:baseline_pts])
    
    # 2. Apply the Hybrid Logic
    # It must be at least 10/12pA, but will scale higher if the cell is noisy
    min_height = max(10.0, 3.0 * noise_std)
    min_prominence = max(12.0, 4.0 * noise_std)

    try:
        peaks, peaks_dict = signal.find_peaks(
            -signal_filtered,  # Inverted for downward deflections
            height=(min_height, 200),
            prominence=min_prominence,    
            distance=int(100 * ms_points), # 100ms temporal exclusion
            width=int(2 * ms_points)
        )
        return peaks_dict['peak_heights']
    except Exception as e:
        print(f"Error in IPSC peak detection: {e}")
        return []

# Inside your calculate_inhibitory_synaptic_activity loop:
# 

##########################################
########### HELPER FUNCITONS #############
##########################################

def get_automatic_cursors(abf):
    """
    Returns a list of 5 indices [c1, c2, c3, c4, c5] based on the pulse timing.
    Dynamically selects the reference channel and adjusts threshold based on units.
    """
    v_signal, c_signal, v_unit, c_unit = get_signals_automated(abf)

    # --- 1. LÓGICA DINÁMICA DE SELECCIÓN DE CANAL Y UMBRAL ---
    current_protocols = [
        "VmREC",
        "APrheobase", "APrheobase - Copy", 
        "IORelationship", "IORelationship-with megative CS"
    ]
    
    if abf.protocol in current_protocols:
        reference_signal = c_signal
        
        # LA SOLUCIÓN: Ajuste dinámico de unidades
        # El comando DAC es una señal muy limpia. Un salto de 5 pA es suficiente.
        if 'nA' in c_unit:
            threshold = 0.005  # 5 pA expresados en nA
        else:
            threshold = 5.0    # 5 pA
            
    else:
        reference_signal = v_signal
        threshold = 0.1        # 0.1 mV
        
    # --- 2. DETECCIÓN DEL PULSO ---
    diff_sig = np.diff(reference_signal)
    pulse_indices = np.where(abs(diff_sig) > threshold)[0] 

    total_points = len(reference_signal)
    ms = abf.dataPointsPerMs

    # CASE 1: No pulse detected (like in VmREC)
    if len(pulse_indices) < 2:
        # Spread cursors across the whole 60s for RMP stability analysis
        c1 = int(100 * ms)          
        c2 = int(total_points * 0.25)
        c3 = int(total_points * 0.5)
        c4 = int(total_points * 0.75)
        c5 = total_points - 1       
        return [c1, c2, c3, c4, c5]

    # CASE 2: Pulse detected
    start = pulse_indices[0]
    end = pulse_indices[-1]
    
    c1 = int(10 * ms)               
    c2 = start - int(10 * ms)       
    c3 = start + 1                  
    c4 = end - int(20 * ms)         
    c5 = end + int(20 * ms)         
    
    # Safety: Ensure c5 doesn't exceed signal length
    c5 = min(c5, total_points - 1)
    
    return [c1, c2, c3, c4, c5]


def pre_processing(abf, fs, sweep=0, channel=0, plot_it=False, save_plot=False, cell_path = ""):
    """
    Applies Band-pass and Notch filtering with dynamic title parameters.
    """
    try:
        abf.setSweep(sweep, channel=channel)
        
        if fs <= 0:
            raise ValueError(f"Invalid sampling rate: {fs} Hz")

        v_signal, c_signal, v_unit, c_unit = get_signals_automated(abf)
        nyq = 0.5 * fs

        # 1. Band-pass Setup
        low_cut = 1.0
        high_cut = 600.0  # Or 1000.0 as per your previous comment
        
        if high_cut >= nyq:
            high_cut = nyq * 0.9
            print(f"⚠️ Warning: Nyquist limit hit. Adjusting high_cut to {high_cut:.1f} Hz")

        b, a = signal.butter(N=4, Wn=[low_cut/nyq, high_cut/nyq], btype='band', output='ba') #type: ignore
        # Apply to whichever signal is your target (v_signal or c_signal)
        filtered_v = signal.filtfilt(b, a, c_signal)

        # 2. Notch Filter Setup
        notch_freq = 50.0
        applied_notch = None
        if fs > (notch_freq * rheobase_factor):
            b_notch, a_notch = signal.iirnotch(notch_freq, 30.0, fs)
            filtered_v = signal.filtfilt(b_notch, a_notch, filtered_v)
            applied_notch = notch_freq

        if plot_it: 
            # Pass the filter bounds to the plotting function
            fig = plot_filtered_signal(fs, abf, sweep, c_signal, filtered_v, 
                                 low_cut, high_cut, applied_notch, plot_it)
            display(fig)
            
        if save_plot:
            # Pass the filter bounds to the plotting function
            fig = plot_filtered_signal(fs, abf, sweep, c_signal, filtered_v, 
                                 low_cut, high_cut, applied_notch)
            save_abf_plot_in_outputs(fig, cell_path, abf, extra="_sweep_" + str(sweep))

        return filtered_v

    except Exception as e:
        print(f"❌ Error in pre_processing (Sweep {sweep}): {e}")
        return None
    


def plot_filtered_signal(fs, abf, sweep, v_signal, filtered_v, low_cut, high_cut, notch_freq, plot_it = False):
    time = abf.sweepX # Time in seconds

    # Metrics
    baseline_idx = int(0.1 * fs)
    baseline_segment = filtered_v[:baseline_idx]
    std_trace = np.std(filtered_v)
    std_baseline = np.std(baseline_segment)
    
    # Constructing the dynamic title
    notch_str = f" + {notch_freq}Hz Notch" if notch_freq else ""
    filter_title = f"Filtered: Bandpass {low_cut}-{high_cut:.1f}Hz{notch_str}"

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True, sharey=True)
    
    ax1.set_title(f"Raw Data - {abf.abfID} (Sweep {sweep})")
    ax1.plot(time, v_signal, linewidth=0.5, color='gray', label='Original')
    ax1.set_ylabel("Amplitude")
    ax1.legend(loc='upper right')

    # Use the dynamic title here
    ax2.set_title(filter_title)
    ax2.plot(time, filtered_v, color='hotpink', linewidth=0.5, label='Filtered')
    ax2.set_ylabel("Amplitude")
    ax2.set_xlabel("Time (s)")
    ax2.legend(loc='upper right')

    fig.tight_layout()

    if plot_it:
        print(f"--- Noise Analysis (Sweep {sweep}) ---")
        print(f"Filter Specs: {low_cut}Hz to {high_cut:.1f}Hz | Notch: {notch_freq}Hz")
        print(f"Standard deviation (Baseline): {std_baseline:.4f}")

    return fig


def analyze_synaptic_events(abf, signal_filtered):
    ms_points = abf.dataPointsPerMs

    # Adaptive thresholds based on the noise floor of this specific trace.
    # Using the first 100ms as a quiet baseline estimate.
    baseline_pts = int(100 * ms_points)
    noise_std = np.std(signal_filtered[:baseline_pts])
    min_height = max(5.0, 3.0 * noise_std)
    min_prominence = max(3.0, 2.0 * noise_std)

    min_width = int(1.5 * ms_points)
    max_width = int(25.0 * ms_points)  # expanded: large-amplitude EPSCs decay slowly

    try:
        inv = -signal_filtered
        peaks_filtered, peaks_dict = signal.find_peaks(inv,
                                 height=(min_height, 150),
                                 prominence=min_prominence,
                                 distance=int(10 * ms_points),
                                 width=(min_width, max_width))

        return peaks_dict['peak_heights']
    except:
        return []


def spike_features(abf, cursors):
    ms = abf.dataPointsPerMs
    s_start = float(cursors[2] / ms) 
    s_end = float(cursors[3] / ms)

    v_signal, current_signal, v_unit, c_unit = get_signals_automated(abf)

    trace = {
        'T': abf.sweepX * 1000, 
        'V': v_signal,
        'stim_start': [s_start],
        'stim_end': [s_end]
    }

    efel.api.set_setting('Threshold', -25.0) # Standard threshold for hippocampal cells
    efel.api.set_setting('DerivativeThreshold', 10.0)
    
    feature_names = ['AP_amplitude', 'AP_width', 'peak_voltage', 'AHP_depth', 'AP_begin_voltage', 'AP_rise_rate', 'AP_fall_rate', 'mean_frequency']

    feature_values = efel.get_feature_values(
        traces=[trace],
        feature_names=feature_names,
        parallel_map=None,
        return_list=True,
        raise_warnings=False
    )

    # Return the dictionary of lists if the first trace has detected features
    if feature_values and feature_values[0] is not None and feature_values[0].get('AP_amplitude') is not None:
        return feature_values[0]
    
    return None



##########################################
############ PRINT AND PLOT ############## 
##########################################
def plot_cursor_for_analysis_v1(abf, cursors_list):
    """
    Plots the voltage and current traces, zooming in on the cursors 
    to ensure legibility.
    """

    # Convert indices to Time (ms)
    cursors_time = [c / abf.dataPointsPerMs for c in cursors_list]
    
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(12, 7))
    
    for sweep in abf.sweepList:
        abf.setSweep(sweep)
        time_ms = abf.sweepX * 1000

        v_trace, c_trace, v_unit, c_unit = get_signals_automated(abf)
        
        ax1.plot(time_ms, v_trace, alpha=0.5, linewidth=0.8, label=f"Sweep {sweep}")
        ax2.plot(time_ms, c_trace, alpha=0.5, linewidth=0.8)

    # Plot cursors with staggered labels to prevent overlap
    for i, c_t in enumerate(cursors_time):
        ax1.axvline(c_t, linestyle="--", color='red', alpha=0.6)
        # Use alternate heights for labels to increase readability
        y_pos = ax1.get_ylim()[1] if ((i+1) % 2 == 0) else ax1.get_ylim()[1] * 0.3
        ax1.text(c_t, y_pos, f"C{i+1}", color='red', fontsize=10, 
                 fontweight='bold', ha='center')

    # --- DYNAMIC ZOOM LOGIC ---
    # We define the zoom area from 50ms before C1 to 100ms after C5
    zoom_start = max(0, cursors_time[0] - 50)
    zoom_end = min(time_ms[-1], cursors_time[-1] + 100)
    
    plt.xlim(zoom_start, zoom_end)
    # ---------------------------

    # Place the legend outside or in the best empty spot
    ax1.legend(loc='lower left', fontsize='small', ncol=2) # ncol=2 makes it more compact

    ax1.set_title(f"WP2 Feature Extraction: Focused View\nProtocol: {abf.protocol} | ID: {abf.abfID}")
    ax1.set_ylabel(f"Voltage - Membrane Potential ({v_unit})")
    ax2.set_ylabel(f"Current - Applied Current ({c_unit})")
    ax2.set_xlabel("Time (ms)")
    
    ax1.grid(True, linestyle=':', alpha=0.4)
    ax2.grid(True, linestyle=':', alpha=0.4)
    
    plt.tight_layout()
    return fig

def plot_cursor_for_analysis(abf, cursors_list):
    """
    Plots the voltage and current traces, zooming in on the cursors 
    to ensure legibility.
    """
    # 1. ORDENAR LOS CURSORES: Garantiza que el zoom y las etiquetas sean consistentes
    cursors_list = sorted(cursors_list)

    # Convert indices to Time (ms)
    cursors_time = [c / abf.dataPointsPerMs for c in cursors_list]
    
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(12, 7))
    
    for sweep in abf.sweepList:
        abf.setSweep(sweep)
        time_ms = abf.sweepX * 1000

        v_trace, c_trace, v_unit, c_unit = get_signals_automated(abf)
        
        ax1.plot(time_ms, v_trace, alpha=0.5, linewidth=0.8, label=f"Sweep {sweep}")
        ax2.plot(time_ms, c_trace, alpha=0.5, linewidth=0.8)

    # 2. SISTEMA DE COORDENADAS RELATIVO:
    # Esto permite colocar texto basado en el porcentaje de altura del gráfico (0 a 1),
    # ignorando completamente los valores reales de voltaje (que pueden ser negativos).
    trans = ax1.get_xaxis_transform() 

    # Plot cursors with staggered labels and bounding boxes
    for i, c_t in enumerate(cursors_time):
        ax1.axvline(c_t, linestyle="--", color='red', alpha=0.6)
        
        # Alternating heights
        y_pos = 0.95 if ((i+1) % 2 == 0) else 0.80
        
        # Create a bounding box (bbox) for the text
        box_style = dict(facecolor='white', edgecolor='red', alpha=0.9, boxstyle='round,pad=0.2')
        
        # ha='left' pushes the text to the right of the cursor line
        ax1.text(c_t, y_pos, f" C{i+1} ", color='black', fontsize=10, 
                 fontweight='bold', ha='left', va='center', transform=trans,
                 bbox=box_style)

    # --- DYNAMIC ZOOM LOGIC ---
    if cursors_time:
        zoom_start = max(0, cursors_time[0] - 50)
        zoom_end = min(time_ms[-1], cursors_time[-1] + 100)
        ax1.set_xlim(zoom_start, zoom_end)
    # ---------------------------

    # Place the legend in the bottom plot (ax2) to declutter the top plot (ax1)
    # ax1.legend(loc='lower left', fontsize='small', ncol=2) # ncol=2 makes it more compact

    # Shift 10 pixels right (X=10) and 0 pixels up (Y=0)
    offset = transforms.ScaledTranslation(10/72, 0/72, fig.dpi_scale_trans)

    ax1.legend(
        loc='lower left', 
        bbox_to_anchor=(0, 0), 
        bbox_transform=ax1.transAxes + offset, 
        fontsize='small', 
        ncol=2
    )


    ax1.set_title(f"WP2 Feature Extraction: Focused View\nProtocol: {abf.protocol} | ID: {abf.abfID}")
    ax1.set_ylabel(f"Voltage - Membrane Potential ({v_unit})")
    ax2.set_ylabel(f"Current - Applied Current ({c_unit})")
    ax2.set_xlabel("Time (ms)")
    
    ax1.grid(True, linestyle=':', alpha=0.4)
    ax2.grid(True, linestyle=':', alpha=0.4)
    
    plt.tight_layout()
    return fig

def plot_abf(abf):
    """
    Plots all sweeps of an .abf file using the SIGNAL_SOURCE_MAP to ensure 
    correct assignment of Voltage (mV) and Current (pA) axes.
    """
    
    # Use a larger figure size for better visibility of temporal dynamics
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(10, 6))

    for sweep in abf.sweepList:
        # Standardize on channel 0 for primary recordings
        abf.setSweep(sweep, channel=0)
        
        time_ms = abf.sweepX * 1000 

        # Use the mapping to handle V-Clamp vs I-Clamp dynamics
        voltage_trace, current_trace, v_unit, c_unit = get_signals_automated(abf)
        
        # Plotting with higher alpha for distinguishability
        ax1.plot(time_ms, voltage_trace, alpha=0.7, label=f"Sweep {sweep}")
        ax2.plot(time_ms, current_trace, alpha=0.7)

    # Place the legend outside or in the best empty spot
    ax1.legend(loc='upper right', fontsize='small', ncol=2) # ncol=2 makes it more compact

    # Academic labeling and units for the Master's Thesis 
    ax1.set_ylabel(f"Voltage - Membrane Potential ({v_unit})")
    ax2.set_ylabel(f"Current - Applied Current ({c_unit})")
    ax2.set_xlabel("Time (ms)")
    
    ax1.set_title(f"Raw Recording: {abf.abfID} | Protocol: {abf.protocol}")
    
    # Grid and layout improvements for scannability
    ax1.grid(True, linestyle=':', alpha=0.5)
    ax2.grid(True, linestyle=':', alpha=0.5)
    
    plt.tight_layout()
    return fig


def print_cell_features(cell_id, data):
    
    # --- HELPERS PARA EVITAR CRASHES ---
    def is_empty(val):
        if val is None: return True
        if isinstance(val, (list, np.ndarray, dict)) and len(val) == 0: return True
        return False

    def fmt_val(val, format_str="{:.2f}", default="Missing"):
        """Retorna el valor formateado o 'Missing' si el dato no existe."""
        return format_str.format(val) if val is not None else default

    def safe_stats(vals):
        """Calcula media/std devolviendo strings si los datos fallan."""
        if is_empty(vals): return "Missing", "0.0"
        try:
            v_clean = np.array(vals, dtype=float)
            return f"{np.mean(v_clean):.2f}", f"{np.std(v_clean):.2f}"
        except:
            return "Error", "0.0"

    # --- HEADER ---
    print(f"\n╔" + "═"*67 + "╗")
    print(f"║ {'NEUROTHESIS REPORT: ' + cell_id:<65} ║")
    status = "PATHOLOGICAL (Kainic Acid)" if data.get('is_pathological') else "CONTROL"
    print(f"║ {'Phenotype: ' + status:<65} ║")
    print("╠" + "═"*67 + "╣")

    # 1. PASSIVE PROPERTIES (Vm, Ri, Cp)
    print(f"║ {'--- PASSIVE PROPERTIES ---':<65} ║")
    passive_map = {
        'RMP': ('Vm', 'mV'), 
        'R_in': ('Ri', 'mOhm'),
        'C_in': ('Cp', 'pF')
    }
    for key, (name, unit) in passive_map.items():
        vals = data.get(key)
        avg, std = safe_stats(vals)
        if avg not in ["Missing", "Error"]:
            print(f"║   • {name:<26}: {avg:>10} ± {std:<5} {unit:<6} ║")
        else:
            print(f"║   • {name:<26}: {avg:<30} ║")

    # 2. SYNAPTIC ACTIVITY
    print("╠" + "═"*67 + "╣")
    print(f"║ {'--- SYNAPTIC ACTIVITY ---':<65} ║")
    for syn_type, label in [('Excitatory_synaptic_activity', 'EPSC'), 
                            ('Inhibitory_synaptic_activity', 'IPSC')]:
        syn_dict = data.get(syn_type, {})
        # Verificación segura si syn_dict no es un diccionario
        amps = syn_dict.get('amplitude') if isinstance(syn_dict, dict) else None
        
        if not is_empty(amps):
            avg_amp, std_amp = safe_stats(amps)
            freq = syn_dict.get('frequency', len(amps) if amps is not None else 0)
            print(f"║   • {label} Frequency {'':<11}: {fmt_val(freq, '{:>12.2f}')} peaks/s     ║")
            print(f"║   • Avg {label} Amplitude {'':<7}: {avg_amp:>8} ± {std_amp:<5} pA        ║")
        else:
            print(f"║   • {label} Data {'':<16}: {'COMING SOON':<25} ║")

    # 3. ACTION POTENTIAL KINETICS & EXCITABILITY
    print("╠" + "═"*67 + "╣")
    print(f"║ {'--- AP KINETICS & EXCITABILITY ---':<65} ║")
    ap = data.get('AP_metrics')
    
    if ap and isinstance(ap, dict) and not is_empty(ap.get('rheobase')):
        rh_raw = ap.get('rheobase')
        rh_corr = rh_raw * rheobase_factor if rh_raw is not None else None
        
        print(f"║   • Rheobase (Corrected xfactor) {'':<7}: {fmt_val(rh_corr, '{:>8.3f}')} pA           ║")
        print(f"║   • Rheobase (Raw) {'':<16}: {fmt_val(rh_raw, '{:>8.3f}')} pA           ║")
        print(f"║   • Threshold (Onset) {'':<13}: {fmt_val(ap.get('onset'), '{:>8.2f}')} mV           ║")
        print(f"║   • Membrane Depol. {'':<15}: {fmt_val(ap.get('membrane_depol'), '{:>8.2f}')} mV           ║")
        print(f"║   • AP Amplitude {'':<18}: {fmt_val(ap.get('amplitude'), '{:>8.2f}')} mV           ║")
        print(f"║   • AP Half-Width {'':<17}: {fmt_val(ap.get('width'), '{:>8.2f}')} ms           ║")
        
        fr_list = data.get('Firing_rate')
        if not is_empty(fr_list):
            print(f"║   • Firing Rate (per sweep) {'':<36} ║")
            for i, val in enumerate(fr_list):
                print(f"║          ↳ Sweep {i:02d}: {fmt_val(val, '{:>8.2f}')} Spikes/Hz {'':<23} ║")
    else:
        print(f"║   • AP Metrics {'':<19}: {'NOT DETECTED':<25} ║")

    # 4. IONIC CURRENTS
    print("╠" + "═"*67 + "╣")
    print(f"║ {'--- IONIC CURRENTS (FULL TRACE) ---':<65} ║")
    current_types = {
        'Na_currents': 'Sodium (Na+)',
        'K_currents': 'Potassium (IRK)',
        'Hyperpolarizaton_activated_currents': 'Ih (H-current)'
    }

    for key, name in current_types.items():
        val = data.get(key)
        if not is_empty(val):
            print(f"║   • {name:<45} ║")
            for i, current_val in enumerate(val):
                print(f"║          ↳ Sweep {i:02d}: {fmt_val(current_val, '{:>8.2f}')} pA {'':<28} ║")
        else:
            print(f"║   • {name:<30}: {'IN PROGRESS':<25} ║")

    print("╚" + "═"*67 + "╝\n")



    
def check_cell_protocols(cell_path):
    """
    Lee todos los archivos .abf de una carpeta de célula y 
    lista los protocolos encontrados.
    """
    if not cell_path.exists():
        print(f"❌ La ruta no existe: {cell_path}")
        return

    abf_files = list(cell_path.glob("**/*.abf"))
    
    print(f"\n🔍 Analizando protocolos para la célula: {cell_path.name}")
    print(f"   Se han encontrado {len(abf_files)} archivos .abf")
    print("-" * 50)

    found_protocols = set() # Usamos un set para no repetir nombres

    for abf_file in abf_files:
        try:
            abf = pyabf.ABF(abf_file)
            protocol_name = abf.protocol
            found_protocols.add(protocol_name)
            print(f"📄 Archivo: {abf_file.name:<25} | Protocolo: '{protocol_name}'")
        except Exception as e:
            print(f"❌ Error leyendo {abf_file.name}: {e}")
    


def map_csv_to_structured_data(flat_data):
    """
    Transforms flat CSV rows into the nested dictionary expected by print_cell_features.
    """
    structured_data = {}

    # 1. Phenotype
    # Assuming 'Control' means False, anything else (or Target 1) means True
    phenotype = str(flat_data.get('Phenotype', '')).lower()
    structured_data['is_pathological'] = (phenotype != 'control')

    # 2. Passive Properties
    # The print function's safe_stats expects lists, so we wrap the means in lists
    structured_data['RMP'] = [flat_data.get('RMP_mean')] if flat_data.get('RMP_mean') is not None else []
    structured_data['R_in'] = [flat_data.get('R_in_mean')] if flat_data.get('R_in_mean') is not None else []
    structured_data['C_in'] = [flat_data.get('C_in_mean')] if flat_data.get('C_in_mean') is not None else []

    # 3. Synaptic Activity
    structured_data['Excitatory_synaptic_activity'] = {
        'amplitude': [flat_data.get('EPSC_amp_mean')] if flat_data.get('EPSC_amp_mean') is not None else [],
        'frequency': flat_data.get('EPSC_freq')
    }
    
    structured_data['Inhibitory_synaptic_activity'] = {
        'amplitude': [flat_data.get('IPSC_amp_mean')] if flat_data.get('IPSC_amp_mean') is not None else [],
        'frequency': flat_data.get('IPSC_freq')
    }

    # 4. AP Kinetics & Excitability
    # Note: Your print function multiplies rheobase by 2. If 'Rheobase_xfactor' in CSV 
    # is ALREADY multiplied, we divide by 4 here so the print function handles it correctly.
    rheo_xfactor = flat_data.get('Rheobase_xfactor')
    raw_rheo = rheo_xfactor / rheobase_factor if rheo_xfactor is not None else None

    structured_data['AP_metrics'] = {
        'rheobase': raw_rheo,
        'onset': flat_data.get('AP_Threshold'),
        'membrane_depol': flat_data.get('Membrane_Depol'),
        'amplitude': flat_data.get('AP_Amplitude'),
        'width': flat_data.get('AP_HalfWidth')
    }

    # 5. Firing Rates & Sweeps (Extracting numbered sweeps automatically)
    def extract_sweeps(prefix):
        """Helper to pull sweep data like FR_Sweep_00, K_Sweep_01 in order."""
        sweeps = []
        for i in range(100): # Assuming max 100 sweeps
            key = f"{prefix}_{i:02d}"
            if key in flat_data:
                val = flat_data.get(key)
                if val is not None: 
                    sweeps.append(val)
            else:
                break # Stop if we don't find the next sweep number
        return sweeps

    structured_data['Firing_rate'] = extract_sweeps('FR_Sweep')
    structured_data['K_currents'] = extract_sweeps('K_Sweep')
    structured_data['Hyperpolarizaton_activated_currents'] = extract_sweeps('Ih_Sweep')
    structured_data['Na_currents'] = extract_sweeps('Na_Sweep') # Assuming you might add this later

    return structured_data


def print_cell_info_from_database(cell_id, csv_file_name):
    """
    Fetches cell data from a CSV database, parses it into a dictionary,
    and passes it to the formatted print function.
    """
    try:
        # 1. Load the database using our professional I/O module!
        # It automatically knows to look in the correct config directory.
        df = load_data(csv_file_name, input_dir=config.DIRECTORIES["databases"])
        
        # 2. Find the specific cell
        cell_info = df.loc[df['Cell_ID'] == cell_id]
        
        if cell_info.empty:
            print(f"❌ Error: Cell ID '{cell_id}' not found in the database.")
            return

        # 3. Convert the pandas row to a standard dictionary
        raw_dict = cell_info.iloc[0].to_dict()
        
        # 4. Parse stringified lists/dicts back into Python objects
        parsed_data = {}
        for key, value in raw_dict.items():
            if isinstance(value, str) and (value.startswith('{') or value.startswith('[')):
                try:
                    parsed_data[key] = ast.literal_eval(value)
                except (ValueError, SyntaxError):
                    parsed_data[key] = value 
            else:
                parsed_data[key] = None if pd.isna(value) else value
                
        # 5. Call our formatting function (assuming map_csv_to_structured_data is defined)
        structured_data = map_csv_to_structured_data(parsed_data)
        print_cell_features(parsed_data['Cell_ID'], structured_data)

    except FileNotFoundError:
        print(f"❌ Error: The file {csv_file_name} could not be found.")
    except Exception as e:
        print(f"⚠️ An unexpected error occurred: {e}")