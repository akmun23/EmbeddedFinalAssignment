#!/usr/bin/env bash
# Reconstruct the project without overwriting existing Vivado/Vitis workspaces.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
target=acquisition
if [[ "${1:-}" == gesture ]]; then target=gesture; shift; fi
mode="${1:-all}"
case "$mode" in
    all|vivado|hardware|software|check) ;;
    -h|--help)
        echo "Usage: ./setup.sh [gesture] [all|vivado|hardware|software|check]"
        echo "  gesture   Build GeoCNN, Direct CNN and SNN integration (default target: acquisition)"
        echo "  all       Rebuild FPGA hardware and Vitis application (default)"
        echo "  vivado    Recreate Vivado project only"
        echo "  hardware  Create/implement hardware and export XSA (gesture: can use existing project)"
        echo "  software  Build platform/application from generated or explicitly selected XSA"
        echo "  check     Detect installed tools without building anything"
        echo "Gesture outputs: Vivado/GestureIntegration and VitisFiles/GestureIntegration."
        echo "Set INTEGRATION_BUILD_DIR / INTEGRATION_VITIS_DIR for a separate gesture build."
        echo "Raw acquisition build artifacts use IMU_BUILD_DIR (default: .build)."
        echo "The raw Vivado project is created at Vivado/IMU_data_transmitter."
        exit 0 ;;
    *) echo "Unknown mode: $mode" >&2; exit 2 ;;
esac
export IMU_BUILD_DIR="$(realpath -m "${IMU_BUILD_DIR:-$root/.build}")"
export IMU_JOBS="${IMU_JOBS:-2}"
if [[ -n "${IMU_XSA:-}" ]]; then export IMU_XSA="$(realpath -m "$IMU_XSA")"; fi
# Prefer explicit tool paths, then PATH, then AMD installation folders.
vivado="${VIVADO:-$(command -v vivado || true)}"
vitis="${VITIS:-$(command -v vitis || true)}"
if [[ -z "$vivado" || -z "$vitis" ]]; then
    for release in 2026.1 2025.2; do
        for base in /tools/Xilinx /tools/AMD /opt/Xilinx /opt/AMD /opt/amd /opt "$HOME"/Xilinx "$HOME"/AMD "$HOME" "$HOME"/* "$HOME"/*/*; do
            for layout in "$base/$release" "$base"; do
                if [[ -x "$layout/Vivado/bin/vivado" && -x "$layout/Vitis/bin/vitis" ]]; then
                    vivado="$layout/Vivado/bin/vivado"
                    vitis="$layout/Vitis/bin/vitis"
                    break 3
                elif [[ -x "$layout/Vivado/$release/bin/vivado" && -x "$layout/Vitis/$release/bin/vitis" ]]; then
                    vivado="$layout/Vivado/$release/bin/vivado"
                    vitis="$layout/Vitis/$release/bin/vitis"
                    break 3
                fi
            done
        done
    done
fi
vivado="${VIVADO:-$vivado}"
vitis="${VITIS:-$vitis}"
if [[ -z "$vivado" || -z "$vitis" ]]; then
    echo "Could not locate Vivado and Vitis. Install both (2025.2 or 2026.1), or set VIVADO and VITIS to their executable paths." >&2
    exit 1
fi
vivado="$(command -v "$vivado")"
vitis="$(command -v "$vitis")"
vivado_release="$("$vivado" -version | sed -nE 's/.*[Vv]ivado v([0-9]+\.[0-9]+).*/\1/p' | head -1)"
vitis_release="$("$vitis" -v | sed -nE 's/.*Vitis v([0-9]+\.[0-9]+).*/\1/p' | head -1)"
if [[ "$vivado_release" != "$vitis_release" || ! "$vivado_release" =~ ^(2025\.2|2026\.1)$ ]]; then
    echo "Use a matching Vivado/Vitis 2025.2 or 2026.1 pair (found $vivado_release / $vitis_release)." >&2
    exit 1
fi
echo "Vivado $vivado_release: $vivado"
echo "Vitis  $vitis_release: $vitis"
if [[ "$vivado_release" == 2026.1 ]]; then
    echo "2026.1 support is experimental."
fi
[[ "$mode" == check ]] && exit 0

if [[ "$target" == gesture ]]; then
    export INTEGRATION_BUILD_DIR="$(realpath -m "${INTEGRATION_BUILD_DIR:-$root/Vivado/GestureIntegration}")"
    export INTEGRATION_VITIS_DIR="$(realpath -m "${INTEGRATION_VITIS_DIR:-$root/VitisFiles/GestureIntegration}")"
    export IMU_BUILD_DIR="$(realpath -m "${GESTURE_HLS_DIR:-$root/Vivado}")"
    export INTEGRATION_IP_DIR="$IMU_BUILD_DIR/ip"
    xpr="$INTEGRATION_BUILD_DIR/VivadoIntegration.xpr"
    xsa="$INTEGRATION_BUILD_DIR/GestureIntegration.xsa"
    workspace="$INTEGRATION_VITIS_DIR"
    elf="$workspace/GestureCapture/build/GestureCapture.elf"
    vivado_script=setup_integration_vivado.tcl
    vitis_script=setup_integration_vitis.py
    cores=(imu_compensate FIR_lowpass IIR_lowpass geometry_features geometry_cnn direct_cnn SNN)
    vivado_args=()
else
    xpr="$root/Vivado/IMU_data_transmitter/Vivado.xpr"
    xsa="$IMU_BUILD_DIR/IMU_data_transmitter_wrapper.xsa"
    workspace="$IMU_BUILD_DIR/vitis"
    elf="$workspace/DataTransmitter/build/DataTransmitter.elf"
    vivado_script=setup_vivado.tcl
    vitis_script=setup_vitis.py
    cores=(imu_compensate FIR_lowpass IIR_lowpass)
    vivado_args=("$IMU_BUILD_DIR")
fi
if [[ "$mode" == all || "$mode" == software ]]; then
    [[ ! -e "$workspace" ]] || { echo "Vitis workspace already exists: $workspace" >&2; exit 1; }
fi

mkdir -p "$IMU_BUILD_DIR"
cd "$IMU_BUILD_DIR"
if [[ "$target" == gesture && "$mode" == hardware && -f "$xpr" ]]; then
    "$vivado" -mode batch -nojournal -nolog -source "$root/scripts/build_integration_hardware.tcl" 2>&1 | tee vivado_setup.log
elif [[ "$mode" != software ]]; then
    [[ ! -e "$xpr" ]] || { echo "Vivado project already exists: $xpr" >&2; exit 1; }
    hls="${VITIS_RUN:-$(dirname "$vitis")/vitis-run}"
    [[ -x "$hls" ]] || { echo "Missing matching vitis-run: $hls" >&2; exit 1; }
    for core in "${cores[@]}"; do
        IMU_HLS_CORE="$core" "$hls" --mode hls --tcl "$root/scripts/setup_hls.tcl" 2>&1 | tee "$core.log"
        [[ -s "$IMU_BUILD_DIR/ip/$core/component.xml" ]] || exit 1
    done
    build=0
    [[ "$mode" == all || "$mode" == hardware ]] && build=1
    "$vivado" -mode batch -nojournal -nolog -source "$root/scripts/$vivado_script" \
        -tclargs "${vivado_args[@]}" "$build" 2>&1 | tee vivado_setup.log
    [[ -f "$xpr" ]] || { echo "Missing Vivado project: $xpr" >&2; exit 1; }
fi
if [[ "$mode" == hardware || "$mode" == all ]]; then
    [[ -s "$xsa" ]] || { echo "Missing hardware export: $xsa" >&2; exit 1; }
fi
if [[ "$mode" == all || "$mode" == software ]]; then
    if [[ "$target" == acquisition ]]; then
        [[ "$mode" == software ]] && xsa="${IMU_XSA:-$xsa}"
        export IMU_XSA="$xsa"
    fi
    [[ -s "$xsa" ]] || { echo "Missing hardware export: $xsa" >&2; exit 1; }
    # AMD CMake may require the bundled OpenSSL libraries.
    amd_root="$(dirname "$(dirname "$(dirname "$(realpath "$vitis")")")")"
    for libs in "$amd_root"/tps/lnx64/cmake-*/libs/Ubuntu; do
        if [[ -d "$libs" ]]; then
            export LD_LIBRARY_PATH="$libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
            break
        fi
    done
    "$vitis" -s "$root/scripts/$vitis_script" 2>&1 | tee vitis_setup.log
    [[ -f "$elf" ]] || { echo "Missing application: $elf" >&2; exit 1; }
fi
echo "Setup complete: $xpr"
