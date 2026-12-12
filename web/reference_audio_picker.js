import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE_ID = "GeneratedAudioReferencePicker";

async function refreshAudioFiles(node) {
  const widget = node.widgets?.find((w) => w.name === "audio_file");
  if (!widget) return;
  try {
    const response = await api.fetchApi(
      "/erotic-dialogue-irodori/audio-files"
    );
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    const values = (data.files ?? []).map((file) => file.value);
    // 読込で復元された選択値を、非同期完了時点で読み直す（競合防止）
    const current = widget.value;
    // 保存済みワークフローの選択値を、一覧に無くても消さない。
    if (current && !values.includes(current)) values.unshift(current);
    if (values.length === 0) values.push("");
    widget.options.values = values;
    if (!current || !values.includes(current)) {
      widget.value = values[0];
    }
  } catch (error) {
    console.warn("[erotic-dialogue-irodori] audio list refresh failed", error);
    const button = node.widgets?.find((w) => w.type === "button");
    if (button) {
      const original = button.name;
      button.name = "一覧取得に失敗（再試行）";
      setTimeout(() => { button.name = original; node.setDirtyCanvas?.(true, true); }, 3000);
    }
  }
  node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
  name: "erotic-dialogue-irodori.reference-audio-picker",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== NODE_ID) return;

    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const result = onNodeCreated?.apply(this, arguments);
      const button = this.addWidget(
        "button",
        "音声一覧を更新",
        null,
        () => refreshAudioFiles(this)
      );
      button.serialize = false;
      // 置いた直後にも一度だけ一覧を入れる。以後は手動更新。
      refreshAudioFiles(this);
      return result;
    };

    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const result = onConfigure?.apply(this, arguments);
      // ワークフロー読込後、保存されていた選択値を保ったまま一覧を入れる。
      refreshAudioFiles(this);
      return result;
    };
  },
});
