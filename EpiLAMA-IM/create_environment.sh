#!/usr/bin/env bash

conda env create -f environment.yml
conda activate EpiLAMA-IM

# Fix libstdc++ CXXABI_1.3.15 mismatch (system libstdc++ too old for ICU/sqlite)
# Use conda's libstdc++ so libicui18n.so.78 finds the right ABI
mkdir -p $CONDA_PREFIX/etc/conda/activate.d
printf '%s\n' 'export _OLD_LD_LIBRARY_PATH=$LD_LIBRARY_PATH' 'export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH' > $CONDA_PREFIX/etc/conda/activate.d/env_vars.sh
mkdir -p $CONDA_PREFIX/etc/conda/deactivate.d
printf '%s\n' 'export LD_LIBRARY_PATH=$_OLD_LD_LIBRARY_PATH' 'unset _OLD_LD_LIBRARY_PATH' > $CONDA_PREFIX/etc/conda/deactivate.d/env_vars.sh

# Install MHCnuggets with custom patches 
python -m pip install mhcnuggets
# Find the install directory of mhcnuggets Python module
INSTALL_DIR=$(python -c "import mhcnuggets; import os; print(os.path.dirname(mhcnuggets.__file__))")
# Replace src/models.py with custom models.py
cp custom_data/models.py "$INSTALL_DIR/src/models.py"
# Replace src/predict.py with custom predict.py
cp custom_data/predict.py "$INSTALL_DIR/src/predict.py"

# Install DeepPeptide with custom patches
git clone https://github.com/fteufel/DeepPeptide.git
cp custom_data/utils.py DeepPeptide/predictor/
