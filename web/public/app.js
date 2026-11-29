// Play page: the board (cm-chessboard), the rules (chess.js) and the engine (engine-worker.js, Bulwark in WebAssembly).
import {Chessboard, COLOR, INPUT_EVENT_TYPE, BORDER_TYPE} from "./vendor/cm-chessboard/Chessboard.js"
import {Markers, MARKER_TYPE} from "./vendor/cm-chessboard/extensions/markers/Markers.js"
import {PromotionDialog, PROMOTION_DIALOG_RESULT_TYPE} from "./vendor/cm-chessboard/extensions/promotion-dialog/PromotionDialog.js"
import {Chess} from "./vendor/chess.js/chess.js"

// Strength levels: a node budget per move, plus a chance of a random legal move at the lowest levels.
const LEVELS = {
    1: {go: "go nodes 20", random: 0.5},
    2: {go: "go nodes 60", random: 0.25},
    3: {go: "go nodes 200", random: 0.1},
    4: {go: "go nodes 600", random: 0.03},
    5: {go: "go nodes 2500", random: 0},
    6: {go: "go nodes 12000", random: 0},
    7: {go: "go nodes 60000", random: 0},
    8: {go: "go movetime 2000", random: 0},
}
const MIN_MOVE_MS = 450          // engine moves never appear faster than this
const STORE = "bulwark-play-v1"  // localStorage key: the current game and settings

const $ = (id) => document.getElementById(id)
const game = new Chess()
let human = "w"
let engineReady = false
let thinking = false
let requestId = 0                // ignores a bestmove that arrives after the game was changed

// ---- engine ----
const worker = new Worker("engine-worker.js")
let pending = null
worker.onmessage = ({data}) => {
    if (data.status) {
        const m = data.status.match(/\((\d+)\/(\d+)\)/)
        $("loading-text").textContent = m ? `Downloading the engine… ${Math.round(100 * m[1] / m[2])}%` : "Loading the engine…"
    }
    if (data.ready) {
        engineReady = true
        $("loading").classList.add("hidden")
        update()
        maybeEngineMove()
    }
    if (data.line && data.line.startsWith("bestmove") && pending) {
        const p = pending
        pending = null
        p(data.line.split(" ")[1])
    }
}

function engineBestMove(goCommand) {
    const moves = game.history({verbose: true}).map((m) => m.from + m.to + (m.promotion || ""))
    worker.postMessage("position startpos" + (moves.length ? " moves " + moves.join(" ") : ""))
    return new Promise((resolve) => {
        pending = resolve
        worker.postMessage(goCommand)
    })
}

async function maybeEngineMove() {
    if (!engineReady || thinking || game.isGameOver() || game.turn() === human) return
    thinking = true
    const id = ++requestId
    update()
    const level = LEVELS[$("level").value]
    const started = performance.now()
    let move
    if (Math.random() < level.random) {
        const legal = game.moves({verbose: true})
        const m = legal[Math.floor(Math.random() * legal.length)]
        move = m.from + m.to + (m.promotion || "")
    } else {
        move = await engineBestMove(level.go)
    }
    const wait = MIN_MOVE_MS - (performance.now() - started)
    if (wait > 0) await new Promise((r) => setTimeout(r, wait))
    thinking = false
    if (id !== requestId) { update(); return }
    game.move({from: move.slice(0, 2), to: move.slice(2, 4), promotion: move[4]})
    await board.setPosition(game.fen(), true)
    afterMove()
}

// ---- board ----
const board = new Chessboard($("board"), {
    position: game.fen(),
    assetsUrl: "vendor/cm-chessboard-assets/",
    style: {cssClass: "default", borderType: BORDER_TYPE.none, animationDuration: 200},
    extensions: [{class: Markers}, {class: PromotionDialog}],
})

function humanMove(from, to, promotion) {
    try {
        game.move({from, to, promotion})
    } catch {
        board.setPosition(game.fen())
        return
    }
    board.setPosition(game.fen(), true)
    afterMove()
    maybeEngineMove()
}

function inputHandler(event) {
    if (event.type === INPUT_EVENT_TYPE.moveInputStarted) {
        if (!engineReady || thinking || game.isGameOver() || game.turn() !== human) return false
        const targets = game.moves({square: event.squareFrom, verbose: true})
        board.removeMarkers(MARKER_TYPE.dot)
        for (const m of targets) board.addMarker(MARKER_TYPE.dot, m.to)
        return targets.length > 0
    }
    if (event.type === INPUT_EVENT_TYPE.validateMoveInput) {
        board.removeMarkers(MARKER_TYPE.dot)
        const from = event.squareFrom, to = event.squareTo
        const moves = game.moves({square: from, verbose: true}).filter((m) => m.to === to)
        if (!moves.length) return false
        if (moves[0].promotion) {
            board.showPromotionDialog(to, human === "w" ? COLOR.white : COLOR.black, (result) => {
                if (result.type === PROMOTION_DIALOG_RESULT_TYPE.pieceSelected) humanMove(from, to, result.piece.charAt(1))
                else board.setPosition(game.fen())
            })
            return true
        }
        setTimeout(() => humanMove(from, to), 0)
        return true
    }
    if (event.type === INPUT_EVENT_TYPE.moveInputCanceled) board.removeMarkers(MARKER_TYPE.dot)
}
board.enableMoveInput(inputHandler)

// ---- game state, display ----
function afterMove() {
    save()
    update()
}

function statusText() {
    if (!engineReady) return "Loading the engine…"
    if (game.isCheckmate()) return game.turn() === human ? "Checkmate. Bulwark wins." : "Checkmate. You win!"
    if (game.isStalemate()) return "Draw by stalemate."
    if (game.isThreefoldRepetition()) return "Draw by threefold repetition."
    if (game.isInsufficientMaterial()) return "Draw: insufficient material."
    if (game.isDraw()) return "Draw by the fifty-move rule."
    if (thinking) return "Bulwark is thinking…"
    return (game.inCheck() ? "Check! " : "") + "Your move."
}

function update() {
    $("status").textContent = statusText()
    $("status").classList.toggle("thinking", thinking)
    $("takeback").disabled = thinking || game.history().length === 0
    board.removeMarkers(MARKER_TYPE.square)
    board.removeMarkers(MARKER_TYPE.frameDanger)
    const last = game.history({verbose: true}).at(-1)
    if (last) { board.addMarker(MARKER_TYPE.square, last.from); board.addMarker(MARKER_TYPE.square, last.to) }
    if (game.inCheck()) {
        for (const row of game.board()) for (const sq of row)
            if (sq && sq.type === "k" && sq.color === game.turn()) board.addMarker(MARKER_TYPE.frameDanger, sq.square)
    }
    const list = $("moves")
    list.innerHTML = ""
    const sans = game.history()
    for (let i = 0; i < sans.length; i += 2) {
        const li = document.createElement("li")
        li.textContent = sans[i] + (sans[i + 1] ? "   " + sans[i + 1] : "")
        list.appendChild(li)
    }
    list.scrollTop = list.scrollHeight
}

function save() {
    localStorage.setItem(STORE, JSON.stringify({pgn: game.pgn(), human, level: $("level").value}))
}

function newGame() {
    requestId++
    thinking = false
    const c = $("color").value
    human = c === "r" ? (Math.random() < 0.5 ? "w" : "b") : c
    game.reset()
    worker.postMessage("ucinewgame")
    board.setOrientation(human === "w" ? COLOR.white : COLOR.black)
    board.setPosition(game.fen())
    afterMove()
    maybeEngineMove()
}

$("new-game").onclick = newGame
$("flip").onclick = () => board.setOrientation(board.getOrientation() === COLOR.white ? COLOR.black : COLOR.white)
$("level").onchange = save
$("takeback").onclick = () => {
    if (thinking) return
    game.undo()
    if (game.turn() !== human) game.undo()
    board.setPosition(game.fen())
    afterMove()
}
$("copy-pgn").onclick = async () => {
    const tags = `[Event "Bulwark web"]\n[White "${human === "w" ? "You" : "Bulwark"}"]\n[Black "${human === "b" ? "You" : "Bulwark"}"]\n\n`
    await navigator.clipboard.writeText(tags + game.pgn())
    $("copy-pgn").textContent = "Copied!"
    setTimeout(() => ($("copy-pgn").textContent = "Copy PGN"), 1500)
}

// Restore the last game after a reload.
try {
    const s = JSON.parse(localStorage.getItem(STORE) || "null")
    if (s) {
        if (s.pgn) game.loadPgn(s.pgn)
        human = s.human || "w"
        $("level").value = s.level || "5"
        $("color").value = human
        board.setOrientation(human === "w" ? COLOR.white : COLOR.black)
        board.setPosition(game.fen())
    }
} catch { game.reset() }
update()
