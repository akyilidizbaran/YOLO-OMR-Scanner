"""
OMR Local - Demo Script
Demonstrates OMR scanning with synthetic sheets.
"""

import sys
import json
import logging
import tempfile
import shutil
from pathlib import Path
import argparse

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from omr_local.tools.generate_synthetic_sheet import generate_synthetic_sheet
from omr_local.core.omr import scan_sheet
from omr_local.core.annotate import annotate_result
from omr_local.llm.ollama_client import check_ollama_status

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def print_banner():
    """Print demo banner."""
    print("\n" + "="*60)
    print("  🔍 OMR LOCAL - DEMO")
    print("  Local-first Optical Mark Recognition")
    print("="*60 + "\n")


def check_environment():
    """Check and display environment status."""
    print("📋 Environment Check")
    print("-" * 40)
    
    # Check Python
    print(f"  Python: {sys.version.split()[0]}")
    
    # Check OpenCV
    try:
        import cv2
        print(f"  OpenCV: {cv2.__version__}")
    except ImportError:
        print("  OpenCV: ❌ Not installed")
        return False
    
    # Check Ollama
    ollama_status = check_ollama_status()
    if ollama_status["available"]:
        print(f"  Ollama: ✅ Available at {ollama_status['host']}")
        if ollama_status.get("vision_model"):
            print(f"  Vision Model: ✅ {ollama_status['vision_model']}")
        else:
            print("  Vision Model: ⚠️ Not installed")
            print(f"    💡 {ollama_status.get('instructions', 'Run: ollama pull llava:7b')}")
    else:
        print("  Ollama: ⚠️ Not running (LLM fallback disabled)")
        if ollama_status.get("instructions"):
            print(f"    💡 {ollama_status['instructions']}")
    
    print()
    return True


def run_demo(
    use_api: bool = False,
    keep_files: bool = False,
    seed: int = 42
):
    """
    Run the demo.
    
    Args:
        use_api: If True, use API instead of direct call
        keep_files: If True, don't delete temp files
        seed: Random seed for reproducibility
    """
    print("🚀 Running Demo")
    print("-" * 40)
    
    # Setup paths
    module_dir = Path(__file__).parent.parent
    template_path = str(module_dir / "config" / "template_default.json")
    
    # Create temp directory
    if keep_files:
        temp_dir = module_dir / "runs" / "demo_output"
        temp_dir.mkdir(parents=True, exist_ok=True)
    else:
        temp_dir = Path(tempfile.mkdtemp(prefix="omr_demo_"))
    
    try:
        # Step 1: Generate synthetic sheet
        print("\n1️⃣ Generating synthetic test sheet...")
        sheet_path = temp_dir / "demo_sheet.png"
        
        # Create some known answers
        known_answers = {
            1: "A", 2: "B", 3: "C", 4: "D", 5: "E",
            6: "A", 7: "B", 8: "C", 9: "D", 10: "E",
            11: "AMBIGUOUS",  # Will be marked ambiguously
            12: "A", 13: "B", 14: "C", 15: "D",
            # Rest will be BLANK
        }
        
        path, actual_answers = generate_synthetic_sheet(
            template_path,
            str(sheet_path),
            answers=known_answers,
            seed=seed
        )
        print(f"   ✅ Generated: {path}")
        print(f"   📝 {len([a for a in known_answers.values() if a != 'AMBIGUOUS'])} marked, 1 ambiguous")
        
        # Step 2: Scan the sheet
        print("\n2️⃣ Scanning sheet...")
        
        if use_api:
            # Use API endpoint
            import requests
            print("   📡 Using API at http://localhost:1001...")
            
            with open(sheet_path, 'rb') as f:
                response = requests.post(
                    "http://localhost:1001/scan",
                    files={"file": f}
                )
            
            if response.status_code == 200:
                result = response.json()
            else:
                print(f"   ❌ API error: {response.status_code}")
                print(f"   {response.text}")
                return False
        else:
            # Direct call
            result = scan_sheet(str(sheet_path), template_path)
        
        print(f"   ✅ Scanned: {result['run_id']}")
        
        # Step 3: Show results
        print("\n3️⃣ Results")
        print("-" * 40)
        
        stats = result["statistics"]
        print(f"   Total Questions: {stats['total_questions']}")
        print(f"   ✅ Confident:    {stats['confident']}")
        print(f"   ⚠️  Ambiguous:   {stats['ambiguous']}")
        if 'llm_resolved' in stats:
            print(f"   🤖 LLM Resolved: {stats['llm_resolved']}")
        print(f"   ⬜ Blank:        {stats['blank']}")
        print(f"   📊 Confidence:   {stats['confidence_rate']*100:.1f}%")
        
        if result.get("llm_status"):
            print(f"\n   LLM Status: {result['llm_status']}")
        
        # Step 4: Create annotation
        print("\n4️⃣ Creating annotated image...")
        annotated_path = annotate_result(result, template_path)
        print(f"   ✅ Annotated: {annotated_path}")
        
        # Step 5: Verify some answers
        print("\n5️⃣ Verification (first 5 questions)")
        print("-" * 40)
        
        answers = result["answers"]
        for q in range(1, 6):
            q_key = str(q) if str(q) in answers else q
            if q_key in answers:
                ans = answers[q_key]
                expected = known_answers.get(q, "BLANK")
                match = "✅" if ans["answer"] == expected else "❌"
                print(f"   Q{q}: {ans['answer']:>5} (expected: {expected:>5}) {match} [{ans['source']}]")
        
        # Summary
        print("\n" + "="*60)
        print("  ✅ DEMO COMPLETE")
        print("="*60)
        
        if keep_files:
            print(f"\n📁 Output saved to: {temp_dir}")
            print(f"   - demo_sheet.png")
            print(f"   - {Path(result['output_dir']).name}/")
        
        print("\n💡 Next steps:")
        print("   1. Start server: scripts\\run_dev.bat")
        print("   2. Open browser: http://localhost:1001")
        print("   3. Upload an OMR sheet or use scan-url")
        
        return True
        
    except Exception as e:
        logger.exception("Demo failed")
        print(f"\n❌ Demo failed: {e}")
        return False
        
    finally:
        if not keep_files and temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="OMR Local Demo - Test the OMR scanning pipeline"
    )
    parser.add_argument(
        "--api", action="store_true",
        help="Use API endpoint instead of direct call (server must be running)"
    )
    parser.add_argument(
        "--keep", action="store_true",
        help="Keep generated files after demo"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility"
    )
    
    args = parser.parse_args()
    
    print_banner()
    
    if not check_environment():
        print("❌ Environment check failed. Please install dependencies.")
        sys.exit(1)
    
    success = run_demo(
        use_api=args.api,
        keep_files=args.keep,
        seed=args.seed
    )
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
