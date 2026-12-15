"""Compatibility entry point for the nested ex0.2-2 codec."""
from ex0_quality import main
from ex0_prefix_tree import encode_tree

if __name__ == "__main__":
    main(encoder=encode_tree, initializer="nested4", experiment="ex0.2-2")
