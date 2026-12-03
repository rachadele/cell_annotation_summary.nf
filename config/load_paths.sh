# Source this file: exports each key of config/paths.env that is not already set in the environment.
_pp_cfg="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/paths.env"
while IFS='=' read -r _k _v; do
  case "$_k" in ''|\#*) continue ;; esac
  [ -z "${!_k:-}" ] && export "$_k=$_v"
done < "$_pp_cfg"
unset _pp_cfg _k _v
