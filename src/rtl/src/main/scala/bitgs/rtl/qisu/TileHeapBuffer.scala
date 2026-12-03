package bitgs.rtl.qisu

import bitgs.rtl.BitGSParameters
import bitgs.rtl.memory.{SyncSram, SyncSramParameters}
import chisel3._
import chisel3.util.{RegEnable, log2Ceil}

/** Two-bank heap store. Sibling nodes always occupy different banks. */
final class TileHeapBuffer(parameters: BitGSParameters) extends Module {
  private val entries = parameters.qisu.heapEntries
  private val addressBits = log2Ceil(entries)
  private val rowsPerBank = entries / parameters.qisu.heapBanks
  private val rowBits = log2Ceil(rowsPerBank)
  private val recordBits = parameters.qisu.heapRecordBits

  val io = IO(new Bundle {
    val readAEnable = Input(Bool())
    val readAAddress = Input(UInt(addressBits.W))
    val readAData = Output(new QuantizedIntervalRecord(parameters))
    val readBEnable = Input(Bool())
    val readBAddress = Input(UInt(addressBits.W))
    val readBData = Output(new QuantizedIntervalRecord(parameters))
    val writeEnable = Input(Bool())
    val writeAddress = Input(UInt(addressBits.W))
    val writeData = Input(new QuantizedIntervalRecord(parameters))
  })

  private val banks = Seq.fill(parameters.qisu.heapBanks)(Module(new SyncSram(
    SyncSramParameters(rowsPerBank, recordBits),
  )))
  private val readABank = io.readAAddress(0)
  private val readBBank = io.readBAddress(0)
  private val delayedReadABank = RegEnable(readABank, io.readAEnable)
  private val delayedReadBBank = RegEnable(readBBank, io.readBEnable)

  for (bank <- banks.indices) {
    val selectA = io.readAEnable && readABank === bank.U
    val selectB = io.readBEnable && readBBank === bank.U
    banks(bank).io.readEnable := selectA || selectB
    banks(bank).io.readAddress := Mux(
      selectA,
      io.readAAddress(addressBits - 1, 1),
      io.readBAddress(addressBits - 1, 1),
    )
    banks(bank).io.writeEnable := io.writeEnable && io.writeAddress(0) === bank.U
    banks(bank).io.writeAddress := io.writeAddress(addressBits - 1, 1)
    banks(bank).io.writeData := io.writeData.asUInt
  }

  io.readAData := Mux(
    delayedReadABank === 0.U,
    banks(0).io.readData,
    banks(1).io.readData,
  ).asTypeOf(new QuantizedIntervalRecord(parameters))
  io.readBData := Mux(
    delayedReadBBank === 0.U,
    banks(0).io.readData,
    banks(1).io.readData,
  ).asTypeOf(new QuantizedIntervalRecord(parameters))

  when(io.readAEnable && io.readBEnable) {
    assert(readABank =/= readBBank)
  }
  when(io.writeEnable && io.readAEnable && io.writeAddress === io.readAAddress) {
    assert(false.B, "same-address heap read/write is outside the SRAM contract")
  }
  when(io.writeEnable && io.readBEnable && io.writeAddress === io.readBAddress) {
    assert(false.B, "same-address heap read/write is outside the SRAM contract")
  }
}
