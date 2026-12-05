// Pyodide runner for AgentCircuit code mode.
//
// Launched by agentcircuit/integrations/sandbox.py as:
//   deno run --no-prompt --no-remote --no-npm --no-config \
//            --allow-read=<pyodide_dir> sandbox_runner.ts <pyodide_dir>
// No network, write, env, run, ffi or sys permission. The only channel out
// is stdout JSON lines; tool calls are answered by the host on stdin after
// the host validates them.

const pyodideDir = Deno.args[0];
const enc = new TextEncoder();
const dec = new TextDecoder();

function send(obj: unknown): void {
  Deno.stdout.writeSync(enc.encode(JSON.stringify(obj) + "\n"));
}

const reader = Deno.stdin.readable.getReader();
let buffer = "";
async function readLine(): Promise<string> {
  while (true) {
    const nl = buffer.indexOf("\n");
    if (nl >= 0) {
      const line = buffer.slice(0, nl);
      buffer = buffer.slice(nl + 1);
      return line;
    }
    const { value, done } = await reader.read();
    if (done) throw new Error("host closed stdin");
    buffer += dec.decode(value, { stream: true });
  }
}

let nextId = 1;
async function callTool(name: string, argsJson: string): Promise<string> {
  const id = nextId++;
  send({ type: "tool_call", id, name, args: JSON.parse(argsJson) });
  const reply = JSON.parse(await readLine());
  if (reply.id !== id) throw new Error("bridge protocol error");
  if (reply.error) throw new Error(String(reply.error));
  return JSON.stringify(reply.result);
}

try {
  const job = JSON.parse(await readLine());
  const { loadPyodide } = await import(`file://${pyodideDir}/pyodide.mjs`);
  const pyodide = await loadPyodide({ indexURL: `${pyodideDir}/` });
  let stdout = "";
  pyodide.setStdout({ batched: (s: string) => { stdout += s + "\n"; } });
  pyodide.setStderr({ batched: (s: string) => { stdout += s + "\n"; } });
  pyodide.registerJsModule("agentcircuit_bridge", { call_tool: callTool });
  await pyodide.runPythonAsync(`
import json as _json, agentcircuit_bridge as _bridge
async def call_tool(name, **args):
    return _json.loads(await _bridge.call_tool(name, _json.dumps(args)))
`);
  const value = await pyodide.runPythonAsync(job.code);
  let result: unknown = null;
  if (value !== undefined && value !== null) {
    result = typeof value?.toJs === "function"
      ? value.toJs({ dict_converter: Object.fromEntries })
      : value;
  }
  send({ type: "done", stdout, result });
} catch (err) {
  send({ type: "error", error: String((err as Error)?.message ?? err).slice(0, 2000) });
}
Deno.exit(0);
