// Runs the Bulwark WebAssembly engine off the main thread. The page posts UCI commands as strings and gets back
// {line} for every engine output line, {status} while the engine and its net download, and {ready} once usable.
// A "go" blocks this worker until the search hits its limit, so commands queue up behind it in order.
const queue = []
let ready = false

function send(cmd) {
    Module.ccall("uci", null, ["string"], [cmd])
}

self.Module = {
    locateFile: (path) => "engine/" + path,
    print: (line) => postMessage({line}),
    printErr: () => {},
    setStatus: (status) => { if (status) postMessage({status}) },
    onRuntimeInitialized() {
        send("setoption name EvalFile value /net.nnue")
        send("setoption name Hash value 32")
        ready = true
        postMessage({ready: true})
        while (queue.length) send(queue.shift())
    }
}

onmessage = (e) => {
    if (ready) send(e.data)
    else queue.push(e.data)
}

importScripts("engine/bulwark.js")
