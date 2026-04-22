#!/bin/bash
# Description: Locates PDI in the active Spack env and adds it to PYTHONPATH.
# Usage: source set_pdi_pythonpath.sh

echo "Locating PDI via Spack..."
PDI_DIR=$(spack location -i pdi 2>/dev/null)

if [ -z "$PDI_DIR" ]; then
    echo "Error: Could not find PDI. Are your Spack and Python environments active?"
    return 1 2>/dev/null || exit 1 
fi

PDI_SITE_PACKAGES=$(find "$PDI_DIR" -type d -name "site-packages" 2>/dev/null | head -n 1)

if [ -n "$PDI_SITE_PACKAGES" ]; then
    export PYTHONPATH="$PDI_SITE_PACKAGES:${PYTHONPATH:-}"
    echo "Successfully added PDI to PYTHONPATH!"
    echo "   -> $PDI_SITE_PACKAGES"
else
    echo "Error: Found PDI at $PDI_DIR, but could not find 'site-packages'."
    return 1 2>/dev/null || exit 1
fi
