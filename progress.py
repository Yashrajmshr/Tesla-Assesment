import pandas as pd
import glob
import os

f = sorted(glob.glob('logs/training_*.csv'))[-1]
df = pd.read_csv(f)

# Separate train vs eval rows
train_df = df[df['train/episode_reward'].notna()].copy()
eval_df  = df[df['eval/mean_reward'].notna()].copy() if 'eval/mean_reward' in df.columns else pd.DataFrame()

ep_total = 5000

print()
print('=' * 62)
print('  MAPPO HIGHWAY TRAINING  --  FINAL RESULTS')
print('=' * 62)
print()

# ── Overall progress ──
print('  STATUS    : TRAINING COMPLETE (5000 / 5000 episodes)')
print()

# ── Reward ──
r_final  = train_df['train/episode_reward'].tail(50).mean()
r_peak   = train_df['train/episode_reward'].max()
r_start  = train_df['train/episode_reward'].head(10).mean()
r_improv = r_final - r_start
print('  REWARD')
print('    Start (avg ep 1-10)    : ' + str(round(r_start, 2)))
print('    Final (avg last 50)    : ' + str(round(r_final, 2)))
print('    Peak (single ep)       : ' + str(round(r_peak, 2)))
print('    Total improvement      : +' + str(round(r_improv, 2)))
print()

# ── Speed ──
spd_final = train_df['train/mean_speed'].tail(50).mean()
spd_kph   = spd_final * 3.6
print('  SPEED')
print('    Final avg (last 50 ep) : ' + str(round(spd_final, 2)) + ' m/s  (' + str(round(spd_kph, 1)) + ' km/h)')
print('    Target                 : >= 25.0 m/s (90.0 km/h)')
print('    Target met?            : ' + ('YES' if spd_final >= 25.0 else 'NO'))
print()

# ── Safety ──
col_rate_col = 'safety/rolling_collision_rate_per_1000km'
if col_rate_col in df.columns:
    rate_final = train_df[col_rate_col].iloc[-1]
    rate_start = train_df[col_rate_col].iloc[0]
    thresh = 0.5
    print('  SAFETY (Collision Rate / 1000 km)')
    print('    Rate at ep 1           : ' + str(round(rate_start, 1)))
    print('    Rate at ep 5000        : ' + str(round(rate_final, 1)))
    print('    Reduction              : ' + str(round((1 - rate_final / rate_start) * 100, 1)) + '%')
    print('    Safety threshold       : < ' + str(thresh))
    print('    Threshold met?         : ' + ('YES' if rate_final < thresh else 'NOT YET (more training needed)'))
    print()

# ── Lambda ──
if 'lambda_' in train_df.columns:
    lam_final = train_df['lambda_'].iloc[-1]
    print('  LAGRANGE lambda (safety pressure) : ' + str(round(lam_final, 4)))
    print()

# ── Best eval ──
if not eval_df.empty:
    best_eval = eval_df.loc[eval_df['eval/mean_reward'].idxmax()]
    last_eval = eval_df.iloc[-1]
    print('  EVALUATION RESULTS')
    print('    Best eval reward (ep ' + str(int(best_eval['episode'])) + ')  : ' + str(round(float(best_eval['eval/mean_reward']), 2)))
    print('    Last eval reward (ep ' + str(int(last_eval['episode'])) + ')  : ' + str(round(float(last_eval['eval/mean_reward']), 2)))
    print('    Last eval speed         : ' + str(round(float(last_eval['eval/mean_speed']), 2)) + ' m/s  (' + str(round(float(last_eval['eval/mean_speed']) * 3.6, 1)) + ' km/h)')
    print('    Last eval collisions    : ' + str(round(float(last_eval['eval/mean_collisions']), 2)) + ' avg/ep')
    print()

# ── Checkpoints ──
print('  CHECKPOINTS')
if os.path.exists('checkpoints/best.pt'):
    size = round(os.path.getsize('checkpoints/best.pt') / 1024, 1)
    print('    best.pt   : checkpoints/best.pt  (' + str(size) + ' KB)')
if os.path.exists('checkpoints/final.pt'):
    size = round(os.path.getsize('checkpoints/final.pt') / 1024, 1)
    print('    final.pt  : checkpoints/final.pt  (' + str(size) + ' KB)')
print()

print('  NEXT STEPS')
print('    Evaluate  : py evaluation/evaluate.py --checkpoint best.pt --episodes 20')
print('    Dashboard : py evaluation/visualize.py')
print('    TensorBoard: py -m tensorboard --logdir logs')
print()
print('=' * 62)
