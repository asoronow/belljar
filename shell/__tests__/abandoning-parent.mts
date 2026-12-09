// A process that starts the fake server through the client and never stops it: it
// prints the server's pid once the server is ready, then exits at once when its argument
// is "exit", and otherwise stays until it is killed.
import { join } from "node:path";

import { RpcClient } from "../main/rpc-client.mjs";

const client = new RpcClient({
  command: process.execPath,
  args: [join(import.meta.dirname, "fake-server.mjs")],
});
client.on("status", (status) => {
  if (status === "ready") {
    process.stdout.write(`${String(client.pid)}\n`, () => {
      if (process.argv[2] === "exit") {
        process.exit(0);
      }
    });
  }
});
client.start();
