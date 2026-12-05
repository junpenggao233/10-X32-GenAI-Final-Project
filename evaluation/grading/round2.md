# Round 2: resolve the disagreements

Two graders graded the same 50 videos with `rubric.md`. They disagree on the 57 decisions in `disagreements.csv`
(columns: id, check, gpt, claude, gpt_notes, claude_notes; 1 = pass, 0 = fail).

For each row:
1. Re-read the definition of that check in `rubric.md`. Two reminders from it:
   - **shape** includes the robot links and the gripper: if the robot clearly turns into a different robot or its
     links change form, shape fails. Perspective changes when something moves toward the camera do not count.
   - Mark a failure only when it is clearly visible; if it stays unclear after looking closely, the decision is pass.
2. Look again at the frames of that video: `sheets/<id>.jpg`, and decode more frames from the `wan_mp4` of
   `videos.csv` with ffmpeg into a folder under /tmp if needed (around the times the notes mention).
3. Read both graders' notes. Decide again on your own: the other grader may be right or wrong.

Output (one file per grader, in this folder): `round2_<grader>.csv` with header `id,check,decision,reason` and one
row per row of `disagreements.csv`, same order. `decision` is 1 (pass) or 0 (fail); `reason` names the time and
what is (or is not) visible, in one sentence. Do not change any other file.
