// ===================== Helpers =====================
function $(id) { return document.getElementById(id); }

function fmtPct(x) {
  if (typeof x !== "number" || Number.isNaN(x)) return "—";
  return (x * 100).toFixed(2) + "%";
}

async function fetchTextOrThrow(res) {
  const txt = await res.text();
  if (!res.ok) throw new Error(txt || `HTTP ${res.status}`);
  return txt;
}

function truncateText(s, n = 160) {
  s = (s ?? "").toString();
  if (s.length <= n) return s;
  return s.slice(0, n) + "…";
}

function render2ColTable(containerEl, rows) {
  if (!containerEl) return;
  containerEl.innerHTML = "";

  const table = document.createElement("table");
  table.className = "result-table";

  const thead = document.createElement("thead");
  const trh = document.createElement("tr");
  const th1 = document.createElement("th"); th1.textContent = "category_name";
  const th2 = document.createElement("th"); th2.textContent = "Description";
  trh.appendChild(th1); trh.appendChild(th2);
  thead.appendChild(trh);

  const tbody = document.createElement("tbody");
  rows.forEach(r => {
    const tr = document.createElement("tr");
    const td1 = document.createElement("td"); td1.textContent = r.category_name ?? "—";
    const td2 = document.createElement("td"); td2.textContent = r.mota ?? "—";
    tr.appendChild(td1); tr.appendChild(td2);
    tbody.appendChild(tr);
  });

  table.appendChild(thead);
  table.appendChild(tbody);
  containerEl.appendChild(table);
}

// ===================== Tabs =====================
document.addEventListener("DOMContentLoaded", () => {
  const tabButtons = document.querySelectorAll(".tab-btn");
  const panels = document.querySelectorAll(".tab-panel");

  tabButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      tabButtons.forEach((b) => b.classList.remove("active"));
      panels.forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(btn.dataset.tab).classList.add("active");
    });
  });

  wireTextTab();
  wireFileTab();
});

// ===================== TAB 1: classify single text =====================
function wireTextTab() {
  const desc = $("desc");
  const resultText = $("resultText");
  const predCategory = $("predCategory");
  const predConf = $("predConf");
  const textTableWrap = $("textTableWrap");

  $("btnClearText").addEventListener("click", () => {
    desc.value = "";
    resultText.style.display = "none";
    if (textTableWrap) textTableWrap.innerHTML = "";
  });

  $("btnPredictText").addEventListener("click", async () => {
    const text = (desc.value || "").trim();
    if (!text) return alert("Bạn hãy dán mô tả sản phẩm trước nhé!");

    const topk = 1;
    const max_length = 256;

    const fd = new FormData();
    fd.append("text", text);
    fd.append("topk", String(topk));
    fd.append("max_length", String(max_length));

    resultText.style.display = "block";
    predCategory.textContent = "Danh mục: ...";
    predConf.textContent = "Độ tin cậy: ...";
    if (textTableWrap) textTableWrap.innerHTML = "";

    try {
      const res = await fetch("/classify", { method: "POST", body: fd });
      const txt = await fetchTextOrThrow(res);
      const data = JSON.parse(txt);

      const cat = data.pred_label ?? "—";
      predCategory.textContent = `Danh mục: ${cat}`;
      predConf.textContent = `Độ tin cậy: ${fmtPct(data.pred_score)}`;

      render2ColTable(textTableWrap, [{
        category_name: cat,
        mota: text
      }]);

    } catch (e) {
      predCategory.textContent = "Danh mục: —";
      predConf.textContent = "Độ tin cậy: —";
      if (textTableWrap) textTableWrap.innerHTML = "";
      alert("Error: " + e.message);
    }
  });
}

// ===================== TAB 2: classify file CSV/XLSX =====================
function wireFileTab() {
  const fileInput = $("fileInput");
  const resultFile = $("resultFile");
  const fileStatus = $("fileStatus");
  const fileInfo = $("fileInfo");
  const downloadLink = $("downloadLink");
  const fileTableWrap = $("fileTableWrap");

  $("btnClearFile").addEventListener("click", () => {
    fileInput.value = "";
    resultFile.style.display = "none";
    downloadLink.href = "#";
    if (fileTableWrap) fileTableWrap.innerHTML = "";
  });

  $("btnPredictFile").addEventListener("click", async () => {
    const file = fileInput.files?.[0];
    if (!file) return alert("Bạn hãy chọn file trước nhé!");

    const column = "";       // ví dụ: "description" nếu muốn chỉ định
    const topk = 1;          // ✅ chỉ 1 nhãn
    const max_length = 256;

    const fd = new FormData();
    fd.append("file", file);
    if (column) fd.append("column", column);
    fd.append("topk", String(topk));
    fd.append("max_length", String(max_length));

    // UI loading
    resultFile.style.display = "block";
    fileStatus.textContent = "Trạng thái: Đang xử lý...";
    fileInfo.textContent = `File: ${file.name}`;
    downloadLink.href = "#";
    downloadLink.style.pointerEvents = "none";
    downloadLink.style.opacity = "0.6";
    if (fileTableWrap) fileTableWrap.innerHTML = "";

    try {
      const res = await fetch("/classify_file", { method: "POST", body: fd });
      const txt = await fetchTextOrThrow(res);
      const data = JSON.parse(txt);

      fileStatus.textContent = "Trạng thái: Xong ✅";
      fileInfo.textContent = `Rows: ${data.rows} | Cột mô tả: ${data.text_column}`;

      // ✅ bảng preview 2 cột
      const textCol = data.text_column;
      const preview = Array.isArray(data.preview) ? data.preview : [];

      const rows2col = preview.map(r => ({
        category_name: r.pred_label ?? r.category_name ?? "—",
        mota: truncateText(r[textCol] ?? r.description ?? r.mota ?? "")
      }));

      render2ColTable(fileTableWrap, rows2col);

      // download link
      if (data.download_url) {
        downloadLink.href = data.download_url;
        downloadLink.style.pointerEvents = "auto";
        downloadLink.style.opacity = "1";
        downloadLink.setAttribute("download", "");
      }

    } catch (e) {
      fileStatus.textContent = "Trạng thái: Lỗi ❌";
      downloadLink.href = "#";
      downloadLink.style.pointerEvents = "none";
      downloadLink.style.opacity = "0.6";
      if (fileTableWrap) fileTableWrap.innerHTML = "";
      alert("File error: " + e.message);
    }
  });
}
