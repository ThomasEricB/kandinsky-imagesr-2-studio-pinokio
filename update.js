module.exports = {
  run: [{
    method: "shell.run",
    params: {
      message: "git pull"
    }
  }, {
    // The Space stays on the commit server/serve.py is built on: its later commits replace
    // app.py with a different app. A launcher update moves this commit when serve.py is ready.
    method: "shell.run",
    params: {
      path: "app",
      message: [
        "git fetch",
        "git -c advice.detachedHead=false checkout --force --quiet 3fd9a2f02d9d8ffaf2deb33cfb80e667d02a9332"
      ]
    }
  }, {
    method: "script.start",
    params: {
      uri: "torch.js",
      params: {
        venv: "env",
        path: "app"
      }
    }
  }, {
    method: "shell.run",
    params: {
      venv: "env",
      path: "app",
      message: [
        "uv pip install -r requirements.txt -r ../server/requirements.txt gradio==6.27.0"
      ]
    }
  }, {
    method: "shell.run",
    params: {
      venv: "env",
      path: "app",
      message: "python ../server/check.py"
    }
  }]
}
