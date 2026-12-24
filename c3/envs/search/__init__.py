"""SearchEnv: multi-hop questions answered with a search tool over a fixed paragraph library.

retrieval.py is the tool (BM25 over the library, c3/protocol/tools.py calls it for a role whose `tool` is "search"),
reward.py the reward (HotpotQA's exact match of the Answerer's answer).
"""
