import pandas as pd
from pathlib import Path
import sys
import os

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.simulation.simulator import FleetSimulator

def run_benchmark():
    print("Running automatic benchmark...")
    policies = ["periodic", "ml_deterministic", "ml_robust"]
    scenarios = [
        {"name": "Standard Fleet", "num": 20, "horizon": 365},
        {"name": "Long Term", "num": 20, "horizon": 1000},
    ]
    
    results = []
    
    for scenario in scenarios:
        print(f"\nScenario: {scenario['name']}")
        for policy in policies:
            sim = FleetSimulator(
                num_aircraft=scenario["num"], 
                horizon=scenario["horizon"], 
                policy=policy
            )
            sim.run()
            res = sim.get_results()
            
            results.append({
                "Scenario": scenario["name"],
                "Method": policy,
                "Cost": res["total_cost"],
                "Failures": res["total_failures"],
                "Availability (%)": res["availability"]
            })
            
    df = pd.DataFrame(results)
    
    project_root = Path(__file__).resolve().parents[1]
    docs_dir = project_root / "docs"
    os.makedirs(docs_dir, exist_ok=True)
    
    markdown_table = "| Scenario | Method | Cost | Failures | Availability (%) |\n|---|---|---|---|---|\n"
    for r in results:
        markdown_table += f"| {r['Scenario']} | {r['Method']} | {r['Cost']} | {r['Failures']} | {r['Availability (%)']:.2f} |\n"
    
    with open(docs_dir / "benchmark_results.md", "w") as f:
        f.write("# AeroOpt-AI Benchmark Results\n\n")
        f.write(markdown_table)
        f.write("\n\n*Generated automatically by scripts/run_benchmark.py*")
        
    print("\nBenchmark Complete. Results saved to docs/benchmark_results.md")
    print(markdown_table)

if __name__ == "__main__":
    run_benchmark()
