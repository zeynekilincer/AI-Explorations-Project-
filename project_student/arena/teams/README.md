# Dribble Wizards: AI Explorations ROBO-SOCCER project

Faith Hamilton and Zeynep Kilincer

## Layout
- `teams/<team_name>/`: final team folder (same one uploaded to the tournament dropbox)
- `training/`: scripts that produced the weights
- `models/`: checkpoints referred to in the report


## How training was run
- Initial PPO (Tier 1, vs Random): `python training/train_ppo_first.py`
- Curriculum PPO: `python training/train_ppo_curriculum.py`
- Three-stage + self-play (Box): `python training/train_selfplay_box_v5.py`
Run from the arena root. Evaluation logs are saved in `data/`.

## AUTHORSHIP

### Who wrote what
- Zeynep Kilincer: [PPO training scripts, training and evaluation]
- Faith Hamilton: [tactical agent / hybrid rules]

### Provided by the course (not written by us)
- `grid2v2/`, `baselines/` (including `ScriptedAgent`, `physics.simulate`/`predict`)
- `tools/vs_env.py` (TeamVsEnv), `tools/export_team.py`; our training scripts
  are adapted from these.

### Libraries
Stable-Baselines3, SuperSuit, PettingZoo, PyTorch, NumPy.

### AI assistance
Tool: Claude (Anthropic), used in 
- "can you add mcts to agents.py"
- "W1 D8 L41 can you make some more improvements to the agent"
- "will retraining the agent help at all?"
- "can you make a file to train ppo first, random, then do self play"
- "can you add this functionality: 16 different pass angles with 3 pass speeds between 1 and 3"
- "<json file of game data> and <mp4 of game play> do you see anything that can improve performance?"
- "what is a good team name" -> "those are lame, add more whismy"
- "please make a graphic showing the kick functionality"

Tool: Chatgpt (OpenAI), used in

- Planning the initial PPO implementation for the soccer project.
- Discussing the implementation and its relationship to the course materials.
- Debugging the ConcatVecEnv seed error encountered during initial PPO training.
- Discussing whether additional PPO training and stronger opponents could improve performance.
- Developing and reviewing curriculum training with Random and Scripted opponents.
- Discussing multi-stage PPO training, opponent selection, reward shaping, and self-play.
- Reviewing PPO training configurations, and possible improvements.

We reviewed and can explain all AI-assisted code.
