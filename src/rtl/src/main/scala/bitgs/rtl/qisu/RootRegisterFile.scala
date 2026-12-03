package bitgs.rtl.qisu

import bitgs.rtl.BitGSParameters
import chisel3._

/** Register shadow of heap indices 0, 1, and 2. */
final class RootRegisterFile(parameters: BitGSParameters) extends Module {
  val io = IO(new Bundle {
    val writeEnable = Input(Bool())
    val writeIndex = Input(UInt(2.W))
    val writeData = Input(new QuantizedIntervalRecord(parameters))
    val records = Output(Vec(parameters.qisu.rootRegisterEntries, new QuantizedIntervalRecord(parameters)))
  })

  private val records = Reg(Vec(
    parameters.qisu.rootRegisterEntries,
    new QuantizedIntervalRecord(parameters),
  ))
  when(io.writeEnable && io.writeIndex < parameters.qisu.rootRegisterEntries.U) {
    records(io.writeIndex) := io.writeData
  }
  io.records := records
}
