#!/bin/bash

cd submodules/diff-ntm-rasterization/

rm -rf build
rm -rf dist
rm -rf diff-ntm-rasterization.egg-info

pip install . --no-build-isolation

cd ../..

