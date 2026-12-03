package bitgs.rtl.memory

import chisel3._
import chisel3.util.log2Ceil

final case class SyncSramParameters(depth: Int, dataBits: Int) {
  require(depth > 1)
  require(dataBits > 0)

  val addressBits: Int = log2Ceil(depth)
}

final class SyncSramIO(parameters: SyncSramParameters) extends Bundle {
  val readEnable = Input(Bool())
  val readAddress = Input(UInt(parameters.addressBits.W))
  val readData = Output(UInt(parameters.dataBits.W))
  val writeEnable = Input(Bool())
  val writeAddress = Input(UInt(parameters.addressBits.W))
  val writeData = Input(UInt(parameters.dataBits.W))
}

/** One-read, one-write synchronous SRAM inference boundary.
  *
  * Read data appears one cycle after an enabled read. A same-cycle read and
  * write to the same address is intentionally unspecified so this module maps
  * directly onto foundry 1R1W SRAM macros without bypass logic.
  */
final class SyncSram(parameters: SyncSramParameters) extends Module {
  val io = IO(new SyncSramIO(parameters))

  private val storage = SyncReadMem(parameters.depth, UInt(parameters.dataBits.W))
  io.readData := storage.read(io.readAddress, io.readEnable)
  when(io.writeEnable) {
    storage.write(io.writeAddress, io.writeData)
  }
}
