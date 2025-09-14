import asyncio
import csv
import os
import ollama

# Point Ollama client to remote host
# os.environ["OLLAMA_HOST"] = "http://192.168.40.69:11434"
# os.environ["OLLAMA_NUM_PARALLEL"] = "10"  # allow up to 10 parallel requests

SEM = asyncio.Semaphore(20)  # limit concurrency to 5


async def run_inference(run_id, prompt, model_name):
    """Send a single inference request to Ollama with concurrency control."""
    print(f"[Spawned] Run {run_id} task created")
    async with SEM:
        print(f"[Started] Run {run_id} is sending request...")
        result = await asyncio.to_thread(_do_inference, run_id, prompt, model_name)
        print(f"[Finished] Run {run_id} completed")
        return result


def _do_inference(run_id, prompt, model_name):
    """Blocking Ollama call (runs inside a thread)."""
    response = ollama.chat(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0}
    )
    return run_id, response["message"]["content"]


async def run_consistency_test():
    prompt = "Write a short story on Bermuda Triangle"
    model_name = "llama3.2:latest"
    output_file = "bermuda_triangle_responses.csv"
    total_runs = 100

    # Spawn all tasks
    tasks = [asyncio.create_task(run_inference(i, prompt, model_name)) for i in range(1, total_runs + 1)]

    # Wait for all to complete
    results = await asyncio.gather(*tasks)

    # Save results synchronously
    with open(output_file, mode="w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Run", "Prompt", "Response"])
        for run_id, content in sorted(results, key=lambda x: x[0]):
            writer.writerow([run_id, prompt, content])
            print(f"[Saved] Run {run_id} written to CSV")

    print(f"\nAll {total_runs} runs completed. Results saved to {output_file}")


if __name__ == "__main__":
    asyncio.run(run_consistency_test())
