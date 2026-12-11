create_bd_design GestureIntegration
current_bd_design GestureIntegration
create_bd_intf_port -mode Master -vlnv xilinx.com:interface:ddrx_rtl:1.0 DDR
create_bd_intf_port -mode Master -vlnv xilinx.com:display_processing_system7:fixedio_rtl:1.0 FIXED_IO
foreach name {CS MOSI SCLK} {create_bd_port -dir O $name}
create_bd_port -dir I MISO
create_bd_port -dir I en
create_bd_port -dir I -type rst rst
set_property CONFIG.POLARITY ACTIVE_HIGH [get_bd_ports rst]

# Static block-design containers, following the original transmitter hierarchy.
foreach {design instance} {
    IMU_Data_fetcher IMU_Data_fetcher_0
    DataHandler_parallel DataHandler_0
    bramHandling_gesture bramHandling_0
    ps_side_gesture ps_side_0
    Inference Inference_0
    DFX DFX_0
} {
    set cell [create_bd_cell -type container -reference $design $instance]
    set_property -dict [list CONFIG.ACTIVE_SIM_BD $design.bd CONFIG.ACTIVE_SYNTH_BD $design.bd CONFIG.ENABLE_DFX 0 CONFIG.LIST_SIM_BD $design.bd CONFIG.LIST_SYNTH_BD $design.bd CONFIG.LOCK_PROPAGATE 0] $cell
    set_property SELECTED_SIM_MODEL rtl $cell
}
foreach pin {CS MOSI SCLK MISO en} {
    connect_bd_net [get_bd_ports $pin] [get_bd_pins IMU_Data_fetcher_0/$pin]
}
# Clock tree: the PS (ps_side_0/clk, FCLK1) is the only source of the 125 MHz PL clock.
foreach pin {IMU_Data_fetcher_0/sysclk DataHandler_0/clk bramHandling_0/clk Inference_0/clk DFX_0/clk} {
    connect_bd_net [get_bd_pins ps_side_0/clk] [get_bd_pins $pin]
}
connect_bd_net [get_bd_ports rst] [get_bd_pins ps_side_0/rst]
connect_bd_net [get_bd_pins ps_side_0/capture_rst] [get_bd_pins IMU_Data_fetcher_0/rst] [get_bd_pins DataHandler_0/rst]
foreach {out in} {clk_out fetch_clk dataOUT data_in dataReady activate} {
    connect_bd_net [get_bd_pins IMU_Data_fetcher_0/$out] [get_bd_pins DataHandler_0/$in]
}
# The BRAM writer and the network runner take the same samples.
foreach port {sample_data sample_valid} {
    connect_bd_net [get_bd_pins DataHandler_0/$port] [get_bd_pins bramHandling_0/$port] [get_bd_pins Inference_0/$port]
}
connect_bd_net [get_bd_pins DataHandler_0/sample_reset] [get_bd_pins bramHandling_0/rst] [get_bd_pins Inference_0/rst]
foreach port {commit_valid commit_count result_bits result_sequence result_publish} {
    connect_bd_net [get_bd_pins Inference_0/$port] [get_bd_pins bramHandling_0/$port]
}
# The first real RM, with the same boundary for all future networks.
set network [create_bd_cell -type container -reference GeoCNN NeuralNetwork_0]
set_property -dict [list CONFIG.ACTIVE_SIM_BD GeoCNN.bd CONFIG.ACTIVE_SYNTH_BD GeoCNN.bd CONFIG.ENABLE_DFX 1 CONFIG.LIST_SIM_BD GeoCNN.bd:CNN_NN.bd:SNN_NN.bd CONFIG.LIST_SYNTH_BD GeoCNN.bd:CNN_NN.bd:SNN_NN.bd CONFIG.LOCK_PROPAGATE 0] $network
set_property SELECTED_SIM_MODEL rtl $network
connect_bd_net [get_bd_pins ps_side_0/clk] [get_bd_pins NeuralNetwork_0/clk]
foreach p {icap_clk rst_n icap_rst_n} {
    connect_bd_net [get_bd_pins ps_side_0/$p] [get_bd_pins DFX_0/$p]
}
# Only ready and result_valid pass through DFX isolation.
foreach p {data valid} {
    connect_bd_net [get_bd_pins Inference_0/nn_$p] [get_bd_pins NeuralNetwork_0/nn_$p]
}
connect_bd_net [get_bd_pins NeuralNetwork_0/nn_class] [get_bd_pins Inference_0/nn_class]
foreach p {ready result_valid} {
    connect_bd_net [get_bd_pins NeuralNetwork_0/nn_$p] [get_bd_pins DFX_0/rp_$p]
    connect_bd_net [get_bd_pins DFX_0/nn_$p] [get_bd_pins Inference_0/nn_$p]
}
# Reset the free-running RM with the runner to discard a partial window.
foreach {cell operation} {capture_reset_n not network_reset_n and} {
    create_bd_cell -type inline_hdl -vlnv xilinx.com:inline_hdl:ilvector_logic:1.0 $cell
    set_property -dict [list CONFIG.C_OPERATION $operation CONFIG.C_SIZE 1] [get_bd_cells $cell]
}
connect_bd_net [get_bd_pins DataHandler_0/sample_reset] [get_bd_pins capture_reset_n/Op1]
connect_bd_net [get_bd_pins capture_reset_n/Res] [get_bd_pins network_reset_n/Op1]
connect_bd_net [get_bd_pins DFX_0/cfg_ready] [get_bd_pins Inference_0/cfg_ready] [get_bd_pins network_reset_n/Op2]
connect_bd_net [get_bd_pins network_reset_n/Res] [get_bd_pins NeuralNetwork_0/rst_n]
foreach p {cfg_request cfg_target cfg_done} {
    connect_bd_net [get_bd_pins Inference_0/$p] [get_bd_pins DFX_0/$p]
}
connect_bd_intf_net [get_bd_intf_pins ps_side_0/M_AXI_DFX] [get_bd_intf_pins DFX_0/S_AXI_REG]
connect_bd_intf_net [get_bd_intf_pins DFX_0/M_AXI_MEM] [get_bd_intf_pins ps_side_0/S_AXI_DFX]
foreach port {DDR FIXED_IO} {
    connect_bd_intf_net [get_bd_intf_ports $port] [get_bd_intf_pins ps_side_0/$port]
}
connect_bd_intf_net [get_bd_intf_pins ps_side_0/BRAM_PORTA] [get_bd_intf_pins bramHandling_0/BRAM_PORTA]
assign_bd_address -offset 0x40000000 -range 0x00004000 -target_address_space [get_bd_addr_spaces ps_side_0/processing_system7_0/Data] [get_bd_addr_segs ps_side_0/axi_bram_ctrl_0/S_AXI/Mem0] -force
assign_bd_address -offset 0x40020000 -range 0x1000 -target_address_space [get_bd_addr_spaces ps_side_0/processing_system7_0/Data] [get_bd_addr_segs DFX_0/Controller/s_axi_reg/Reg] -force
assign_bd_address -offset 0x40030000 -range 0x1000 -target_address_space [get_bd_addr_spaces ps_side_0/processing_system7_0/Data] [get_bd_addr_segs DFX_0/Arm/S_AXI/Reg] -force
assign_bd_address -offset 0x00000000 -range 0x20000000 -target_address_space [get_bd_addr_spaces DFX_0/Controller/Data] [get_bd_addr_segs ps_side_0/processing_system7_0/S_AXI_HP0/HP0_DDR_LOWOCM] -force
regenerate_bd_layout
validate_bd_design
save_bd_design
