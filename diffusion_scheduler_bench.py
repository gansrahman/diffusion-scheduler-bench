import time, argparse, torch
from diffusers import (StableDiffusionPipeline, DDIMScheduler, DDPMScheduler, DPMSolverMultistepScheduler, EulerDiscreteScheduler, EulerAncestralDiscreteScheduler, UniPCMultistepScheduler)

SCHEDS = {
    "ddim": DDIMScheduler, "ddpm": DDPMScheduler,
    "dpm++": DPMSolverMultistepScheduler,
    "euler": EulerDiscreteScheduler, "euler_a": EulerAncestralDiscreteScheduler,
    "unipc": UniPCMultistepScheduler,
}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", default="a photo of a cat")
    p.add_argument("--steps", default="20,30,50")
    a = p.parse_args()
    steps = [int(s) for s in a.steps.split(",")]
    pipe = StableDiffusionPipeline.from_pretrained("stabilityai/stable-diffusion-2-1", torch_dtype=torch.float16).to("cuda")
    results = []
    for name, cls in SCHEDS.items():
        pipe.scheduler = cls.from_config(pipe.scheduler.config)
        for s in steps:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            pipe(a.prompt, num_inference_steps=s)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            results.append({"sched": name, "steps": s, "time": elapsed})
            print(f"  {name} ({s}): {elapsed:.2f}s")
    print("\nSorted:")
    for r in sorted(results, key=lambda x: x["time"]):
        print(f"  {r[chr(115)+chr(99)+chr(104)+chr(101)+chr(100)]:10s} {r[chr(115)+chr(116)+chr(101)+chr(112)+chr(115)]:3d} -> {r[chr(116)+chr(105)+chr(109)+chr(101)]:.2f}s")

if __name__ == "__main__":
    main()
