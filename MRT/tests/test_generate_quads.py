from mrt.data.generate_quads import main as generate_main

if __name__ == "__main__":
    import sys
    import tempfile
    sys.argv = [
        "generate_quads.py",
        "--out_dir", tempfile.mkdtemp(prefix="test_quads_"),
        "--target_rows", "20",
        "--batch_size", "4",
        "--temperature", "0.9",  # more diverse output
        "--top_p", "0.95"
    ]
    generate_main()
