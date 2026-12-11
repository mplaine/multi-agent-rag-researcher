import logging
import os

# The tests do not send traces to Langfuse, also when the shell sets Langfuse keys.
os.environ["LANGFUSE_TRACING_ENABLED"] = "false"
# Without keys, the Langfuse SDK logs a warning for each traced call.
logging.getLogger("langfuse").setLevel(logging.ERROR)
