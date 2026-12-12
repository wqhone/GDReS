import argparse
from gdres.training import evaluate


def main():
    parser = argparse.ArgumentParser(description="Test a complete GDReS model")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", default="test_metrics.json")
    args = parser.parse_args()
    evaluate(args.checkpoint, args.data, args.output)


if __name__ == "__main__":
    main()
