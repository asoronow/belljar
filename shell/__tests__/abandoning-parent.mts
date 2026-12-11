// A process that starts the real server through the client, in the home its second argument
// names, and never stops it: it prints the server's pid once the server is ready, then exits
// at once when its first argument is "exit", and otherwise stays until it is killed.
import { RpcClient } from "../main/rpc-client.mjs";
import { fixtureServer } from "../tools/fixture.mjs";

const client = new RpcClient(fixtureServer(process.argv[3] ?? ""));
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
