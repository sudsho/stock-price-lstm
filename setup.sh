#!/bin/bash
# heroku doesnt allow streamlit to bind to its port w/o this little dance.
# the $PORT env var is set by heroku at runtime.
mkdir -p ~/.streamlit/

cat > ~/.streamlit/config.toml <<EOF
[server]
headless = true
port = $PORT
enableCORS = false
EOF

