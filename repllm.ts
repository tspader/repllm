import { getLlama, resolveModelFile, LlamaChatSession } from "node-llama-cpp";
import path from "path";
import * as readline from "readline";

const MODEL_URI = "hf:ggml-org/gemma-3-1b-it-GGUF/gemma-3-1b-it-Q8_0.gguf";
const MODELS_DIR = path.join(import.meta.dir, "models");

async function main() {
  console.log("Resolving model...");
  const modelPath = await resolveModelFile(MODEL_URI, {
    directory: MODELS_DIR,
  });

  console.log("Loading model...");
  const llama = await getLlama();
  const model = await llama.loadModel({ modelPath });
  const context = await model.createContext();
  const session = new LlamaChatSession({ contextSequence: context.getSequence() });

  console.log("Ready!\n");

  const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout,
  });

  rl.on("close", async () => {
    console.log("\nBye!");
    await context.dispose();
    await model.dispose();
    process.exit(0);
  });

  const askQuestion = () => {
    rl.question("> ", async (input) => {
      if (!input.trim()) {
        askQuestion();
        return;
      }

      if (input.toLowerCase() === "exit" || input.toLowerCase() === "quit") {
        rl.close();
        return;
      }

      await session.prompt(input, {
        onTextChunk: (text) => process.stdout.write(text),
      });

      console.log("\n");
      askQuestion();
    });
  };

  askQuestion();
}

main().catch(console.error);
