#!/bin/sh
# The two tasks' images, once: MNIST (handwritten digits) and Fashion-MNIST
# (clothing), about 30 MB gzipped, into data/.
set -e
cd "$(dirname "$0")/.."
mkdir -p data/mnist data/fashion
for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
  curl -sSfL -o "data/mnist/$f.gz" "https://ossci-datasets.s3.amazonaws.com/mnist/$f.gz"
  curl -sSfL -o "data/fashion/$f.gz" "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/$f.gz"
done
echo "data/mnist and data/fashion ready"
