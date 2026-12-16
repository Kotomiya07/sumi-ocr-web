export function threadPlan({
  ios,
  mobile,
  single,
  isolated,
  shared,
  cores,
  memory,
  nested,
  trialFour = false,
}) {
  if (single) return [1, "並列実行に失敗し再試行"];
  if (!isolated) return [1, "Worker の分離なし"];
  if (!shared) return [1, "SharedArrayBuffer なし"];
  if (!nested) return [1, "子 Worker 非対応"];
  if (!(cores > 1)) return [1, "論理コア数が1または不明"];
  if (ios) return [trialFour ? Math.min(4, Math.max(2, cores)) : 2, ""];
  if (mobile && !(memory >= 6)) return [1, "端末メモリが6 GB未満または不明"];
  return [Math.min(cores, mobile ? 2 : 4), ""];
}
