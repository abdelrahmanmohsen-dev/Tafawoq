"""Execution entrypoint for Tafawoq AI Academic Advisor."""

import argparse
import sys
import uvicorn
from src.agent.agent import GeminiQuotaExceededError, GeminiUnavailableError
from src.workflow.graph import AcademicAdvisorAgent
from src.app import SAMPLE_STUDENTS, app


def run_cli(profile: str = "high") -> None:
    student = SAMPLE_STUDENTS.get(profile, SAMPLE_STUDENTS["high"])
    print("=" * 60)
    print(f"Tafawoq AI Academic Advisor — {profile.upper()} Profile")
    print("=" * 60)
    try:
        agent = AcademicAdvisorAgent()
        result = agent.run(student)
        pred = result.get("prediction") or {}
        print(f"Predicted Tier: {pred.get('predicted_label')} ({(pred.get('confidence') or 0) * 100:.1f}% confidence)")
        print(f"Probabilities : {pred.get('probabilities')}")
        print("\nAcademic Guidance:")
        print(result.get("advice"))
        print("=" * 60)
    except GeminiQuotaExceededError as exc:
        print("⚠️  Gemini API Quota Exceeded (429 / ResourceExhausted)")
        print("-" * 60)
        print(str(exc))
        if exc.retry_after:
            print(f"Suggested retry delay: ~{exc.retry_after} seconds.")
        print("\nTip: Add a backup key in your .env file to enable automatic rotation:")
        print("  GOOGLE_API_KEY_FALLBACK=your_backup_gemini_api_key_here")
        print("=" * 60)
        sys.exit(1)
    except GeminiUnavailableError as exc:
        print(f"⚠️ Gemini Agent Initialization Error:\n{exc}")
        print("\nPlease configure GOOGLE_API_KEY in your .env file to enable the Gemini Agent.")
        print("=" * 60)
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tafawoq AI Academic Advisor")
    parser.add_argument("--cli", action="store_true", help="Run CLI demonstration")
    parser.add_argument("--profile", default="high", choices=["high", "middle", "low"])
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.cli:
        run_cli(args.profile)
    else:
        print(f"Starting Tafawoq server on http://127.0.0.1:{args.port}")
        uvicorn.run(app, host="127.0.0.1", port=args.port)
