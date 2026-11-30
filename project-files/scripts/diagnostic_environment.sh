#!/usr/bin/env bash

# Remove only the module's stale PyYAML and the activated venv's site-packages
# from PYTHONPATH. Other module paths (for example SciPy and Protobuf) remain.
filter_diagnostic_pythonpath() {
    local entry
    local venv_site_packages="$PWD/.venv-aloha/lib/python3.11/site-packages"
    local -a entries=()
    local -a kept=()

    IFS=: read -r -a entries <<< "${PYTHONPATH-}"
    for entry in "${entries[@]}"; do
        [[ "$entry" =~ /PyYAML/6\.0-GCCcore-12\.3\.0/ ]] && continue
        [[ "$entry" == "$PWD/project-files" ]] && continue
        if [[ "$entry" == "$venv_site_packages" || "$entry" == "$venv_site_packages/" ]]; then
            continue
        fi
        [[ -n "$entry" ]] && kept+=("$entry")
    done

    local joined
    joined=$(IFS=:; printf '%s' "${kept[*]}")
    export PYTHONPATH="$joined"
    export PYTHONPATH="$PWD/project-files${PYTHONPATH:+:$PYTHONPATH}"
}
