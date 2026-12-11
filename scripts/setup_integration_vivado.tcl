# Create the gesture project from tracked RTL and exported HLS IP.
set here [file dirname [file normalize [info script]]]
set root [file dirname $here]
set src [file join $root VivadoFiles]
set project [file join $root Vivado GestureIntegration]
if {[info exists ::env(INTEGRATION_BUILD_DIR)]} {
    set project [file normalize $::env(INTEGRATION_BUILD_DIR)]
}
set ip_dir [file join $root Vivado ip]
if {[info exists ::env(INTEGRATION_IP_DIR)]} {
    set ip_dir [file normalize $::env(INTEGRATION_IP_DIR)]
}
set build [lindex $argv 0]
if {[file exists [file join $project VivadoIntegration.xpr]]} {error "Integration project already exists: $project"}
create_project VivadoIntegration $project -part xc7z020clg400-1
cd $project
set_property target_language VHDL [current_project]
set_property PR_FLOW 1 [current_project]
set_property XPM_LIBRARIES {XPM_CDC XPM_MEMORY XPM_FIFO} [current_project]
set_property ip_repo_paths [list $ip_dir] [current_project]
update_ip_catalog
foreach core {imu_compensate FIR_lowpass IIR_lowpass geometry_features geometry_cnn direct_cnn SNNClassify} {
    if {![llength [get_ipdefs -all xilinx.com:hls:$core:1.0]]} {error "Missing HLS IP: $core"}
}
foreach f {
    IMU_Data_fetcher/CTRL.vhd IMU_Data_fetcher/addrSM.vhd IMU_Data_fetcher/clock_div.vhd
    DataHandler/imu_sample_cdc.vhd DataHandler/filter_sync.vhd DataHandler/Decimation.vhd
    bramHandling/bram_writer.vhd bramHandling/bram_arbiter.vhd DataHandler/Normalization.vhd
    Inference/window.vhd Inference/inference_scheduler.vhd Inference/network_runner.vhd DFX/dfx_control.vhd
} {
    add_files -norecurse [file join $src $f]
}
# The parallel acquisition design has no mode switches or SPI LEDs.
set fd [open [file join $src "PYNQ-Z2 v1.0.xdc"] r]
set constraints [read $fd]
close $fd
regsub -all -line {^set_property[^\n]*get_ports[^\n]*(sel\[[01]\]|led\[[0-7]\])[^\n]*$} $constraints {} constraints
# The PL clock is the PS clock FCLK1: drop the sysclk pin and clock constraints and derive the
# IMU fetch clock from the PS clock (the PS7 IP defines clk_fpga_1 itself).
regsub -all -line {^[^#\n]*sysclk[^\n]*$} $constraints {} constraints
append constraints "\ncreate_generated_clock -name imu_fetch_clk -source \[get_pins -hierarchical -filter {NAME =~ */processing_system7_0/inst/PS7_i/FCLKCLK?1?}\] -divide_by 24 \[get_pins -quiet -hierarchical -filter {NAME =~ */IMU_Data_fetcher_0/clock_div_0/out_clk}\]\n"
set xdc [file join $project integration.xdc]
set fd [open $xdc w]; puts $fd $constraints; close $fd
add_files -fileset constrs_1 -norecurse $xdc
set floorplan [file join $src NeuralNetwork floorplan.xdc]
add_files -fileset constrs_1 -norecurse $floorplan
set_property USED_IN_SYNTHESIS false [get_files $floorplan]

update_compile_order -fileset sources_1

foreach f {
    IMU_Data_fetcher/IMU_Data_fetcher.tcl DataHandler/DataHandler_parallel.tcl
    bramHandling/bramHandling_gesture.tcl ps_side/ps_side_gesture.tcl Inference/Inference.tcl
    NeuralNetwork/GeoCNN.tcl NeuralNetwork/DirectSNN.tcl DFX/DFX.tcl GestureIntegration/GestureIntegration.tcl
} {
    source [file join $src $f]
}
set top [get_files -quiet */GestureIntegration.bd]
add_files -norecurse [make_wrapper -files $top -top]
set_property top GestureIntegration_wrapper [get_filesets sources_1]
update_compile_order -fileset sources_1
generate_target all $top
# tb_inference_scheduler.vhd also defines tb_dfx_control.
foreach tb {tb_capture_chain tb_window tb_inference_scheduler} {
    set path [file join $src sim $tb.vhd]
    add_files -fileset sim_1 -norecurse $path
    set_property FILE_TYPE {VHDL 2008} [get_files $path]
}
set_property top tb_inference_scheduler [get_filesets sim_1]
# DFX configurations: GeoCNN in the parent run impl_1, the direct CNN and the SNN in child runs that reuse its static part.
set partition GestureIntegration_i/NeuralNetwork_0
create_pr_configuration -name config_0 -partitions [list $partition:GeoCNN_inst_0]
set_property PR_CONFIGURATION config_0 [get_runs impl_1]
set_property STRATEGY Performance_ExplorePostRoutePhysOpt [get_runs impl_1]
foreach {name module} {direct CNN_NN_inst_0 snn SNN_NN_inst_0} {
    create_pr_configuration -name config_$name -partitions [list $partition:$module]
    create_run impl_$name -parent_run impl_1 -flow [get_property FLOW [get_runs impl_1]] -pr_config config_$name \
        -strategy Performance_ExplorePostRoutePhysOpt
}
puts "Integration project: $project/VivadoIntegration.xpr"
close_project
if {$build eq "1"} {
    source [file join $here build_integration_hardware.tcl]
}
