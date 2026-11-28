"""
run_simulation_pipeline.py
Master Pipeline Orchestrator for 4-Bar Active Acoustic System Simulation (V3.1)
Executes:
1. Input dataset verification & generation
2. Room physics & analytical room modes calculation (80-250 Hz)
3. Test 1: Quiet Mode (MIMO FxLMS 80-250Hz modal + 250-600Hz boundary control, 12us vs 100us)
4. Test 2: Speech Privacy Mode (Boundary cancellation + SSN masking, STI casual & confidential)
5. Test 3: 4-Channel Decorrelation Surround Sound (Velvet-Noise, IACC at Center & Corner)
6. Test 4: Binaural A/B Audio Rendering (8 wav files)
"""

import os
import sys
import time

# Ensure src in sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.append(SCRIPT_DIR)

from dataset_generator import create_all_datasets
from room_physics import calculate_room_modes, RoomAcousticsModel
from anc_mimo_engine import run_test1_anc
from privacy_sti_engine import run_test2_privacy
from decorrelation_surround_engine import run_test3_decorrelation
from binaural_renderer import render_all_ab_listening_files


def run_full_pipeline():
    start_time = time.time()
    print("="*85)
    print("STARTING FULL ACOUSTIC SIMULATION & ALGORITHM VERIFICATION PIPELINE V3.1")
    print("="*85)
    
    # Step 1: Datasets
    print("\n>>> STEP 1: GENERATING & NORMALIZING INPUT DATASETS (48 kHz)...")
    create_all_datasets()
    
    # Step 2: Room Physics
    print("\n>>> STEP 2: COMPUTING PHYSICAL ROOM MODES & RIRs (RT60=0.52s)...")
    modes_data = calculate_room_modes(80.0, 250.0)
    print(f"Room Volume: {modes_data['volume_m3']} m^3 | Schroeder Freq: {modes_data['schroeder_frequency_hz']} Hz")
    print(f"Total Standing Wave Modes in 80-250 Hz: {modes_data['total_modes_80_250hz']}")
    
    # Step 3: Test 1 ANC
    print("\n>>> STEP 3: RUNNING TEST 1 — QUIET MODE (MIMO FxLMS + WATERBED EVALUATION)...")
    _, _, table_test1 = run_test1_anc()
    
    # Step 4: Test 2 Privacy
    print("\n>>> STEP 4: RUNNING TEST 2 — SPEECH PRIVACY & STI CALCULATION...")
    res_test2 = run_test2_privacy()
    
    # Step 5: Test 3 Decorrelation
    print("\n>>> STEP 5: RUNNING TEST 3 — 4-CHANNEL SURROUND DECORRELATION & IACC...")
    res_m_test3, res_r_test3 = run_test3_decorrelation()
    
    # Step 6: Test 4 Audio Rendering
    print("\n>>> STEP 6: RENDERING BINAURAL A/B STEREO WAV FILES...")
    render_all_ab_listening_files()
    
    total_elapsed = time.time() - start_time
    print("\n" + "="*85)
    print(f"PIPELINE COMPLETED SUCCESSFULLY IN {total_elapsed:.1f} SECONDS!")
    print("="*85)


if __name__ == "__main__":
    run_full_pipeline()
