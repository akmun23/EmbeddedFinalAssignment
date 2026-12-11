# Processing system, AXI BRAM access and common reset.
create_bd_design ps_side_gesture
current_bd_design ps_side_gesture
create_bd_intf_port -mode Master -vlnv xilinx.com:interface:ddrx_rtl:1.0 DDR
create_bd_intf_port -mode Master -vlnv xilinx.com:display_processing_system7:fixedio_rtl:1.0 FIXED_IO
create_bd_intf_port -mode Master -vlnv xilinx.com:interface:bram_rtl:1.0 BRAM_PORTA
set_property -dict [list CONFIG.MASTER_TYPE BRAM_CTRL CONFIG.READ_WRITE_MODE READ_WRITE] [get_bd_intf_ports BRAM_PORTA]
# The whole PL runs from the PS clock FCLK1 (125 MHz, IO PLL / 8), exported as 'clk'.
create_bd_port -dir O -type clk clk
create_bd_port -dir I -type rst rst
set_property CONFIG.POLARITY ACTIVE_HIGH [get_bd_ports rst]
create_bd_port -dir O -type rst capture_rst
set_property CONFIG.POLARITY ACTIVE_HIGH [get_bd_ports capture_rst]

# Reuse the board-specific PS configuration, not the old single-stream AXI layout.
set processing_system7_0 [create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7:5.5 processing_system7_0]
set fd [open [file join $src ps_side ps_side.tcl] r]
set ps_script [read $fd]; close $fd
set start [string first {set_property -dict [list} $ps_script [string first {set processing_system7_0 [ create_bd_cell} $ps_script]]
set stop [string first {] $processing_system7_0} $ps_script $start]
if {$start < 0 || $stop < 0} {error "Could not locate PS board configuration"}
eval [string range $ps_script $start [expr {$stop+[string length {] $processing_system7_0}]-1}]]
set_property -dict [list CONFIG.PCW_EN_CLK1_PORT 1 CONFIG.PCW_FPGA1_PERIPHERAL_FREQMHZ 125] [get_bd_cells processing_system7_0]
connect_bd_net [get_bd_pins processing_system7_0/FCLK_CLK1] [get_bd_ports clk]
set_property CONFIG.PCW_USE_S_AXI_HP0 1 [get_bd_cells processing_system7_0]
set_property CONFIG.PCW_S_AXI_HP0_DATA_WIDTH 64 [get_bd_cells processing_system7_0]
create_bd_intf_port -mode Master -vlnv xilinx.com:interface:aximm_rtl:1.0 M_AXI_DFX
set_property -dict [list CONFIG.PROTOCOL AXI4LITE CONFIG.DATA_WIDTH 32 CONFIG.ADDR_WIDTH 32] [get_bd_intf_ports M_AXI_DFX]
create_bd_intf_port -mode Slave -vlnv xilinx.com:interface:aximm_rtl:1.0 S_AXI_DFX
set_property -dict [list CONFIG.PROTOCOL AXI4 CONFIG.DATA_WIDTH 32 CONFIG.ADDR_WIDTH 32 CONFIG.READ_WRITE_MODE READ_ONLY] [get_bd_intf_ports S_AXI_DFX]
set_property CONFIG.ASSOCIATED_BUSIF M_AXI_DFX:S_AXI_DFX [get_bd_ports clk]
create_bd_port -dir O -type clk icap_clk
set_property CONFIG.FREQ_HZ 100000000 [get_bd_ports icap_clk]
create_bd_port -dir O -type rst rst_n
create_bd_port -dir O -type rst icap_rst_n
foreach p {rst_n icap_rst_n} {set_property CONFIG.POLARITY ACTIVE_LOW [get_bd_ports $p]}
connect_bd_net [get_bd_pins processing_system7_0/FCLK_CLK0] [get_bd_ports icap_clk]
create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 dfx_ddr
set_property -dict [list CONFIG.NUM_SI 1 CONFIG.NUM_MI 1] [get_bd_cells dfx_ddr]
connect_bd_intf_net [get_bd_intf_ports S_AXI_DFX] [get_bd_intf_pins dfx_ddr/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins dfx_ddr/M00_AXI] [get_bd_intf_pins processing_system7_0/S_AXI_HP0]
connect_bd_net [get_bd_ports clk] [get_bd_pins dfx_ddr/aclk] [get_bd_pins processing_system7_0/S_AXI_HP0_ACLK]
foreach pin {DDR FIXED_IO} {connect_bd_intf_net [get_bd_intf_ports $pin] [get_bd_intf_pins processing_system7_0/$pin]}

create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 ps_reset
set_property -dict [list CONFIG.C_EXT_RESET_HIGH 0 CONFIG.C_AUX_RESET_HIGH 1] [get_bd_cells ps_reset]
create_bd_cell -type inline_hdl -vlnv xilinx.com:inline_hdl:ilconstant:1.0 one
set_property CONFIG.CONST_VAL 1 [get_bd_cells one]
create_bd_cell -type inline_hdl -vlnv xilinx.com:inline_hdl:ilconstant:1.0 zero
set_property CONFIG.CONST_VAL 0 [get_bd_cells zero]
connect_bd_net [get_bd_pins one/dout] [get_bd_pins ps_reset/dcm_locked]
connect_bd_net [get_bd_pins zero/dout] [get_bd_pins ps_reset/aux_reset_in] [get_bd_pins ps_reset/mb_debug_sys_rst]
connect_bd_net [get_bd_pins processing_system7_0/FCLK_RESET0_N] [get_bd_pins ps_reset/ext_reset_in]
create_bd_cell -type inline_hdl -vlnv xilinx.com:inline_hdl:ilvector_logic:1.0 capture_reset
set_property -dict [list CONFIG.C_OPERATION or CONFIG.C_SIZE 1] [get_bd_cells capture_reset]
connect_bd_net [get_bd_ports rst] [get_bd_pins capture_reset/Op1]
connect_bd_net [get_bd_pins ps_reset/peripheral_reset] [get_bd_pins capture_reset/Op2]

create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 axi
set_property CONFIG.NUM_MI 2 [get_bd_cells axi]
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_bram_ctrl:4.1 axi_bram_ctrl_0
set_property -dict [list CONFIG.SINGLE_PORT_BRAM 1 CONFIG.DATA_WIDTH 32] [get_bd_cells axi_bram_ctrl_0]

connect_bd_intf_net [get_bd_intf_pins processing_system7_0/M_AXI_GP0] [get_bd_intf_pins axi/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins axi/M01_AXI] [get_bd_intf_ports M_AXI_DFX]
connect_bd_intf_net [get_bd_intf_pins axi/M00_AXI] [get_bd_intf_pins axi_bram_ctrl_0/S_AXI]
connect_bd_intf_net [get_bd_intf_pins axi_bram_ctrl_0/BRAM_PORTA] [get_bd_intf_ports BRAM_PORTA]
create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 icap_reset
set_property CONFIG.C_AUX_RESET_HIGH 1 [get_bd_cells icap_reset]
connect_bd_net [get_bd_pins processing_system7_0/FCLK_CLK0] [get_bd_pins icap_reset/slowest_sync_clk]
connect_bd_net [get_bd_pins processing_system7_0/FCLK_RESET0_N] [get_bd_pins icap_reset/ext_reset_in]
connect_bd_net [get_bd_pins one/dout] [get_bd_pins icap_reset/dcm_locked]
connect_bd_net [get_bd_pins zero/dout] [get_bd_pins icap_reset/aux_reset_in] [get_bd_pins icap_reset/mb_debug_sys_rst]
set_property CONFIG.C_EXT_RESET_HIGH 0 [get_bd_cells icap_reset]
connect_bd_net [get_bd_pins icap_reset/peripheral_aresetn] [get_bd_ports icap_rst_n]
connect_bd_net [get_bd_pins ps_reset/peripheral_aresetn] [get_bd_ports rst_n] [get_bd_pins dfx_ddr/aresetn] [get_bd_pins axi/aresetn] [get_bd_pins axi_bram_ctrl_0/s_axi_aresetn]
connect_bd_net [get_bd_ports clk] [get_bd_pins processing_system7_0/M_AXI_GP0_ACLK] [get_bd_pins ps_reset/slowest_sync_clk] [get_bd_pins axi/aclk] [get_bd_pins axi_bram_ctrl_0/s_axi_aclk]
connect_bd_net [get_bd_pins capture_reset/Res] [get_bd_ports capture_rst]
assign_bd_address -offset 0x40000000 -range 0x00004000 -target_address_space [get_bd_addr_spaces processing_system7_0/Data] [get_bd_addr_segs axi_bram_ctrl_0/S_AXI/Mem0] -force
assign_bd_address -offset 0x40020000 -range 0x20000 -target_address_space [get_bd_addr_spaces processing_system7_0/Data] [get_bd_addr_segs M_AXI_DFX/Reg] -force
assign_bd_address -offset 0x00000000 -range 0x20000000 -target_address_space [get_bd_addr_spaces S_AXI_DFX] [get_bd_addr_segs processing_system7_0/S_AXI_HP0/HP0_DDR_LOWOCM] -force
regenerate_bd_layout
validate_bd_design
save_bd_design
