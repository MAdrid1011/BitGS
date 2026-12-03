package bitgs.rtl.cbru

import bitgs.rtl.BitGSParameters
import bitgs.rtl.memory.{SyncSram, SyncSramParameters}
import chisel3._
import chisel3.util.{Cat, Mux1H, PopCount, RegEnable, log2Ceil}

/** Banked ping-pong pixel state with a scalar maintenance port and a
  * conflict-free GCU packet port. Every physical bank remains one-read,
  * one-write synchronous SRAM so a foundry macro can replace SyncSram.
  */
final class TilePixelStateBuffer(parameters: BitGSParameters) extends Module {
  private val buffers = parameters.cbru.pixelStateBuffers
  private val banksPerBuffer = parameters.cbru.pixelStateBanksPerBuffer
  private val runtimeReadLanes = parameters.cbru.contributionLanes
  private val runtimeWriteLanes = parameters.cbru.pixelStateBanks
  private val rowsPerBank = parameters.cbru.pixelsPerBuffer / banksPerBuffer
  private val bufferBits = log2Ceil(buffers)
  private val pixelBits = log2Ceil(parameters.cbru.pixelsPerBuffer)
  private val bankBits = log2Ceil(banksPerBuffer)

  val io = IO(new Bundle {
    val readEnable = Input(Bool())
    val readBuffer = Input(UInt(bufferBits.W))
    val readPixel = Input(UInt(pixelBits.W))
    val readData = Output(new PixelState(parameters))
    val writeEnable = Input(Bool())
    val writeBuffer = Input(UInt(bufferBits.W))
    val writePixel = Input(UInt(pixelBits.W))
    val writeData = Input(new PixelState(parameters))

    val runtimeReadValid = Input(UInt(runtimeReadLanes.W))
    val runtimeReadFire = Input(Bool())
    val runtimeReadBuffer = Input(Vec(runtimeReadLanes, UInt(bufferBits.W)))
    val runtimeReadPixel = Input(Vec(runtimeReadLanes, UInt(pixelBits.W)))
    val runtimeReadData = Output(Vec(runtimeReadLanes, new PixelState(parameters)))
    val runtimeClaimAccepted = Output(Bool())

    val runtimeWriteValid = Input(UInt(runtimeWriteLanes.W))
    val runtimeWritePixel = Input(Vec(runtimeWriteLanes, UInt(pixelBits.W)))
    val runtimeWriteData = Input(Vec(runtimeWriteLanes, new PixelState(parameters)))
  })

  private val memories = Seq.fill(buffers, banksPerBuffer)(Module(new SyncSram(
    SyncSramParameters(rowsPerBank, parameters.cbru.pixelStateBits),
  )))
  private val busy = RegInit(VecInit(Seq.fill(buffers)(0.U(parameters.cbru.pixelsPerBuffer.W))))

  private def bankOf(pixel: UInt): UInt = pixel(bankBits - 1, 0)
  private def rowOf(pixel: UInt): UInt = pixel(pixelBits - 1, bankBits)
  private def balancedUIntOr(values: Seq[UInt]): UInt = {
    require(values.nonEmpty)
    var level = values
    while (level.length > 1) {
      level = level.grouped(2).map {
        case Seq(left, right) => left | right
        case Seq(single)      => single
      }.toSeq
    }
    level.head
  }

  private val runtimeReadMatch = Seq.tabulate(buffers, banksPerBuffer) { (buffer, bank) =>
    VecInit((0 until runtimeReadLanes).map { lane =>
      io.runtimeReadFire && io.runtimeReadValid(lane) &&
        io.runtimeReadBuffer(lane) === buffer.U &&
        bankOf(io.runtimeReadPixel(lane)) === bank.U
    })
  }
  for (buffer <- 0 until buffers; bank <- 0 until banksPerBuffer) {
    assert(PopCount(runtimeReadMatch(buffer)(bank)) <= 1.U)
  }

  private val scalarReadBank = bankOf(io.readPixel)
  private val scalarWriteBank = bankOf(io.writePixel)
  for (buffer <- 0 until buffers; bank <- 0 until banksPerBuffer) {
    val memory = memories(buffer)(bank)
    val readMatches = runtimeReadMatch(buffer)(bank)
    val runtimeRead = readMatches.asUInt.orR
    val runtimeReadRow = Mux1H(readMatches, io.runtimeReadPixel.map(rowOf))
    memory.io.readEnable := runtimeRead || (
      io.readEnable && io.readBuffer === buffer.U && scalarReadBank === bank.U
    )
    memory.io.readAddress := Mux(runtimeRead, runtimeReadRow, rowOf(io.readPixel))

    val physicalBank = buffer * banksPerBuffer + bank
    val runtimeWrite = io.runtimeWriteValid(physicalBank)
    memory.io.writeEnable := runtimeWrite || (
      io.writeEnable && io.writeBuffer === buffer.U && scalarWriteBank === bank.U
    )
    memory.io.writeAddress := Mux(
      runtimeWrite,
      rowOf(io.runtimeWritePixel(physicalBank)),
      rowOf(io.writePixel),
    )
    memory.io.writeData := Mux(
      runtimeWrite,
      io.runtimeWriteData(physicalBank).asUInt,
      io.writeData.asUInt,
    )
  }

  private val delayedReadBuffer = RegEnable(io.readBuffer, io.readEnable)
  private val delayedReadBank = RegEnable(scalarReadBank, io.readEnable)
  private val allReadData = Wire(Vec(
    buffers * banksPerBuffer,
    UInt(parameters.cbru.pixelStateBits.W),
  ))
  for (buffer <- 0 until buffers; bank <- 0 until banksPerBuffer) {
    allReadData(buffer * banksPerBuffer + bank) := memories(buffer)(bank).io.readData
  }
  private val scalarReadIndex = Cat(delayedReadBuffer, delayedReadBank)
  io.readData := allReadData(scalarReadIndex).asTypeOf(new PixelState(parameters))

  private val delayedRuntimeReadValid = RegNext(
    Mux(io.runtimeReadFire, io.runtimeReadValid, 0.U),
    0.U,
  )
  private val delayedRuntimeReadBuffer = RegEnable(
    io.runtimeReadBuffer,
    io.runtimeReadValid.orR,
  )
  private val delayedRuntimeReadPixel = RegEnable(
    io.runtimeReadPixel,
    io.runtimeReadValid.orR,
  )
  for (lane <- 0 until runtimeReadLanes) {
    val index = Cat(
      delayedRuntimeReadBuffer(lane),
      bankOf(delayedRuntimeReadPixel(lane)),
    )
    io.runtimeReadData(lane) := Mux(
      delayedRuntimeReadValid(lane),
      allReadData(index),
      0.U,
    ).asTypeOf(new PixelState(parameters))
  }

  private val claimBankConflicts = for {
    buffer <- 0 until buffers
    bank <- 0 until banksPerBuffer
  } yield {
    val claims = VecInit((0 until runtimeReadLanes).map { lane =>
      io.runtimeReadValid(lane) &&
        io.runtimeReadBuffer(lane) === buffer.U &&
        bankOf(io.runtimeReadPixel(lane)) === bank.U
    })
    PopCount(claims) > 1.U
  }
  private val readBankConflict = VecInit(claimBankConflicts).asUInt.orR
  private val claimedPixelBusy = VecInit((0 until runtimeReadLanes).map { lane =>
    io.runtimeReadValid(lane) &&
      busy(io.runtimeReadBuffer(lane))(io.runtimeReadPixel(lane))
  })
  private val anyClaimedPixelBusy = claimedPixelBusy.asUInt.orR
  io.runtimeClaimAccepted := !readBankConflict && !anyClaimedPixelBusy

  private val claimMasks = Wire(Vec(buffers, UInt(parameters.cbru.pixelsPerBuffer.W)))
  private val releaseMasks = Wire(Vec(buffers, UInt(parameters.cbru.pixelsPerBuffer.W)))
  for (buffer <- 0 until buffers) {
    claimMasks(buffer) := balancedUIntOr((0 until runtimeReadLanes).map { lane =>
      Mux(
        io.runtimeReadFire && io.runtimeReadValid(lane) &&
          io.runtimeReadBuffer(lane) === buffer.U,
        1.U(parameters.cbru.pixelsPerBuffer.W) << io.runtimeReadPixel(lane),
        0.U,
      )
    })
    releaseMasks(buffer) := balancedUIntOr((0 until banksPerBuffer).map { bank =>
      val physicalBank = buffer * banksPerBuffer + bank
      Mux(
        io.runtimeWriteValid(physicalBank),
        1.U(parameters.cbru.pixelsPerBuffer.W) << io.runtimeWritePixel(physicalBank),
        0.U,
      )
    })
    assert((claimMasks(buffer) & releaseMasks(buffer)) === 0.U)
    busy(buffer) := (busy(buffer) | claimMasks(buffer)) & ~releaseMasks(buffer)
  }
}
