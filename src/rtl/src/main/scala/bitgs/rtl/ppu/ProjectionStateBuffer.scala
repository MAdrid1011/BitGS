package bitgs.rtl.ppu

import bitgs.rtl.BitGSParameters
import bitgs.rtl.memory.{SyncSram, SyncSramParameters}
import chisel3._
import chisel3.util.{Decoupled, PopCount, PriorityEncoder, log2Ceil}

/** Sixteen-bank synchronous projection-state store.
  *
  * Task batches must contain at most one state address per bank. This is the
  * hardware contract enforced by the PPU task packer and permits one compact
  * 1R1W SRAM macro per lane instead of a multiported state register file.
  */
final class ProjectionStateBuffer(parameters: BitGSParameters) extends Module {
  private val banks = parameters.ppu.projectionStateBanks
  private val lanes = parameters.ppu.lanes
  private val bankBits = log2Ceil(banks)
  private val rowBits = log2Ceil(parameters.ppu.projectionStateRowsPerBank)
  private val stateBits = parameters.ppu.coordinateBits * 8

  val io = IO(new Bundle {
    val readInput = Flipped(Decoupled(new ProjectionBatch(parameters)))
    val readOutput = Decoupled(new ProjectionExecutionBatch(parameters))
    val writeInput = Flipped(Decoupled(new ProjectionStateWriteBatch(parameters)))
  })

  private val memories = Seq.fill(banks)(Module(new SyncSram(SyncSramParameters(
    depth = parameters.ppu.projectionStateRowsPerBank,
    dataBits = stateBits,
  ))))
  private val resultValid = RegInit(false.B)
  private val resultWork = Reg(new ProjectionBatch(parameters))
  private val resultLaneBanks = Reg(Vec(lanes, UInt(bankBits.W)))

  io.readInput.ready := !resultValid || io.readOutput.ready
  io.readOutput.valid := resultValid
  io.readOutput.bits.work := resultWork
  io.writeInput.ready := true.B

  private val bankReadData = Wire(Vec(banks, UInt(stateBits.W)))
  for (bank <- 0 until banks) {
    val readMatches = VecInit((0 until lanes).map { lane =>
      lane.U < io.readInput.bits.count &&
        io.readInput.bits.tasks(lane).stateAddress(bankBits - 1, 0) === bank.U
    })
    val readLane = PriorityEncoder(readMatches.asUInt)
    val readAddress = io.readInput.bits.tasks(readLane).stateAddress
    memories(bank).io.readEnable := io.readInput.fire && readMatches.asUInt.orR
    memories(bank).io.readAddress := readAddress(bankBits + rowBits - 1, bankBits)

    val writeMatches = VecInit((0 until lanes).map { lane =>
      io.writeInput.bits.lanes(lane).valid &&
        io.writeInput.bits.lanes(lane).address(bankBits - 1, 0) === bank.U
    })
    val writeLane = PriorityEncoder(writeMatches.asUInt)
    val writeEntry = io.writeInput.bits.lanes(writeLane)
    memories(bank).io.writeEnable := io.writeInput.fire && writeMatches.asUInt.orR
    memories(bank).io.writeAddress := writeEntry.address(bankBits + rowBits - 1, bankBits)
    memories(bank).io.writeData := writeEntry.state.asUInt
    bankReadData(bank) := memories(bank).io.readData

    when(io.readInput.fire) {
      assert(PopCount(readMatches) <= 1.U)
    }
    when(io.writeInput.fire) {
      assert(PopCount(writeMatches) <= 1.U)
    }
    when(io.readInput.fire && io.writeInput.fire &&
      readMatches.asUInt.orR && writeMatches.asUInt.orR) {
      assert(
        readAddress(bankBits + rowBits - 1, bankBits) =/=
          writeEntry.address(bankBits + rowBits - 1, bankBits),
      )
    }
  }

  for (lane <- 0 until lanes) {
    io.readOutput.bits.states(lane) :=
      bankReadData(resultLaneBanks(lane)).asTypeOf(new ProjectionState(parameters))
  }

  when(io.readInput.fire) {
    resultValid := true.B
    resultWork := io.readInput.bits
    for (lane <- 0 until lanes) {
      resultLaneBanks(lane) := io.readInput.bits.tasks(lane).stateAddress(bankBits - 1, 0)
    }
  }.elsewhen(io.readOutput.fire) {
    resultValid := false.B
  }
}
