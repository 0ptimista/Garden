```{=html}
<%
  const statusMap = {
    active: { label: "进行中", cls: "is-active" },
    paused: { label: "已暂停", cls: "is-paused" },
    completed: { label: "已结束", cls: "is-done" },
  };

  const fmtMoney = (n) => {
    if (!Number.isFinite(n)) return "—";
    return "$" + n.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  };

  const fmtNum = (n, maxDigits = 6) => {
    if (!Number.isFinite(n)) return "—";
    return n.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: maxDigits });
  };

  const formatDuration = (dateStr) => {
    if (!dateStr) return "";
    const m = String(dateStr).match(/^(\d{4})-(\d{1,2})-(\d{1,2})/);
    if (!m) return "";
    const start = new Date(Number(m[1]), Number(m[2]) - 1, Number(m[3]));
    const now = new Date();
    if (start > now) return "";

    let years = now.getFullYear() - start.getFullYear();
    let months = now.getMonth() - start.getMonth();
    let days = now.getDate() - start.getDate();

    if (days < 0) {
      const prevMonthDays = new Date(now.getFullYear(), now.getMonth(), 0).getDate();
      days += prevMonthDays;
      months -= 1;
    }
    if (months < 0) {
      months += 12;
      years -= 1;
    }

    const parts = [];
    if (years > 0) parts.push(`${years}年`);
    if (months > 0 || years > 0) parts.push(`${months}个月`);
    parts.push(`${days}天`);
    return parts.join("");
  };
%>
<div class="exp-root" id="exp-root">
  <% for (const exp of items) { %>
    <%
      const st = statusMap[exp.status] || statusMap.active;
      const symbol = String(exp.symbol || "").toUpperCase();
      const rawTrades = Array.isArray(exp.trades) ? exp.trades : [];
      const rawSnapshots = Array.isArray(exp.snapshots) ? exp.snapshots : [];
      const relatedPosts = Array.isArray(exp.related_posts) ? exp.related_posts : [];
      const isSnapshotMode = rawSnapshots.length > 0 && rawTrades.length === 0;

      const trades = rawTrades.map((t) => {
        const price = Number(t.price);
        let shares = t.shares != null && t.shares !== "" ? Number(t.shares) : NaN;
        let amount = t.amount != null && t.amount !== "" ? Number(t.amount) : NaN;
        if (!Number.isFinite(shares) && Number.isFinite(amount) && Number.isFinite(price) && price > 0) {
          shares = amount / price;
        }
        if (!Number.isFinite(amount) && Number.isFinite(shares) && Number.isFinite(price)) {
          amount = shares * price;
        }
        return {
          date: t.date || "—",
          price,
          shares,
          amount,
          note: t.note || "",
        };
      });

      const snapshots = rawSnapshots
        .map((s) => {
          const totalCost = s.total_cost != null && s.total_cost !== "" ? Number(s.total_cost) : NaN;
          let avgPrice = s.avg_price != null && s.avg_price !== "" ? Number(s.avg_price) : NaN;
          let totalShares = s.total_shares != null && s.total_shares !== "" ? Number(s.total_shares) : NaN;
          if (!Number.isFinite(totalShares) && Number.isFinite(totalCost) && Number.isFinite(avgPrice) && avgPrice > 0) {
            totalShares = totalCost / avgPrice;
          }
          if (!Number.isFinite(avgPrice) && Number.isFinite(totalCost) && Number.isFinite(totalShares) && totalShares > 0) {
            avgPrice = totalCost / totalShares;
          }
          return {
            date: s.date || "—",
            totalCost,
            avgPrice,
            totalShares,
          };
        })
        .sort((a, b) => String(b.date).localeCompare(String(a.date)));

      let totalShares = NaN;
      let totalCost = NaN;
      let avgPrice = NaN;

      if (isSnapshotMode) {
        const latest = snapshots[0];
        totalShares = latest.totalShares;
        totalCost = latest.totalCost;
        avgPrice = latest.avgPrice;
      } else {
        totalShares = trades.reduce((sum, t) => sum + (Number.isFinite(t.shares) ? t.shares : 0), 0);
        totalCost = trades.reduce((sum, t) => sum + (Number.isFinite(t.amount) ? t.amount : 0), 0);
        avgPrice = totalShares > 0 ? totalCost / totalShares : NaN;
      }

      const runningDuration = formatDuration(exp.started);
      const qtyDigits = exp.asset_type === "crypto" ? 6 : 4;
      const hasPositionSize = Number.isFinite(totalCost) && totalCost > 0 && Number.isFinite(totalShares) && totalShares > 0;
    %>
    <section
      class="exp-card"
      id="<%= exp.id || symbol.toLowerCase() %>"
      data-exp-card
      data-symbol="<%= symbol %>"
      data-avg-price="<%= Number.isFinite(avgPrice) ? avgPrice : '' %>"
    >
      <header class="exp-header">
        <div class="exp-title-row">
          <h2 class="exp-title"><%= exp.title %></h2>
          <span class="exp-status <%= st.cls %>"><%= st.label %></span>
        </div>
        <div class="exp-meta">
          <% if (symbol) { %><span>标的：<code><%= symbol %></code></span><% } %>
          <% if (exp.platform) { %><span>平台：<%= exp.platform %></span><% } %>
          <% if (exp.started) { %>
            <span>开始于 <%= exp.started %><% if (runningDuration) { %>（已运行 <span data-started="<%= exp.started %>"><%= runningDuration %></span>）<% } %></span>
          <% } %>
          <% if (!isSnapshotMode && trades.length) { %>
            <span>共 <%= trades.length %> 笔交易</span>
          <% } %>
        </div>
        <% if (exp.summary) { %>
          <p class="exp-summary"><%= exp.summary %></p>
        <% } %>
        <div class="exp-detail-slot" data-exp-detail-slot="<%= exp.id || symbol.toLowerCase() %>" hidden></div>
      </header>

      <div class="exp-stats<%= hasPositionSize ? '' : ' is-compact' %>">
        <div class="exp-stat">
          <div class="exp-stat-label">平均成本价</div>
          <div class="exp-stat-value"><%= fmtMoney(avgPrice) %></div>
        </div>
        <div class="exp-stat">
          <div class="exp-stat-label">最新市价</div>
          <div class="exp-stat-value" data-field="latest-price">—</div>
          <div class="exp-stat-sub" data-field="price-updated">待加载行情</div>
        </div>
        <div class="exp-stat">
          <div class="exp-stat-label">当前收益率</div>
          <div class="exp-stat-value" data-field="return-pct">—</div>
        </div>
        <% if (hasPositionSize) { %>
        <div class="exp-stat">
          <div class="exp-stat-label">累计持仓</div>
          <div class="exp-stat-value"><%= fmtNum(totalShares, qtyDigits) %></div>
        </div>
        <% } %>
      </div>

      <% if (isSnapshotMode) { %>
        <div class="exp-table-wrap">
          <table class="exp-table">
            <thead>
              <tr>
                <th>快照日期</th>
                <% if (hasPositionSize) { %><th class="is-num">累计投入</th><% } %>
                <th class="is-num">平均成本价</th>
              </tr>
            </thead>
            <tbody>
              <% for (const s of snapshots) { %>
                <tr>
                  <td class="is-date"><%= s.date %></td>
                  <% if (hasPositionSize) { %><td class="is-num"><%= fmtMoney(s.totalCost) %></td><% } %>
                  <td class="is-num"><%= fmtMoney(s.avgPrice) %></td>
                </tr>
              <% } %>
            </tbody>
          </table>
        </div>
      <% } else if (trades.length) { %>
        <div class="exp-table-wrap">
          <table class="exp-table">
            <thead>
              <tr>
                <th>日期</th>
                <th class="is-num">成交价</th>
                <th class="is-num">数量</th>
                <th class="is-num">投入金额</th>
                <th>备注</th>
              </tr>
            </thead>
            <tbody>
              <% for (const t of [...trades].reverse()) { %>
                <tr>
                  <td class="is-date"><%= t.date %></td>
                  <td class="is-num"><%= fmtMoney(t.price) %></td>
                  <td class="is-num"><%= fmtNum(t.shares, qtyDigits) %></td>
                  <td class="is-num"><%= fmtMoney(t.amount) %></td>
                  <td class="is-note"><%= t.note || "—" %></td>
                </tr>
              <% } %>
            </tbody>
          </table>
        </div>
      <% } else { %>
        <p class="exp-empty">暂未录入数据。</p>
      <% } %>

      <% if (relatedPosts.length) { %>
        <footer class="exp-related">
          <span class="exp-related-label">相关文章：</span>
          <% for (const post of relatedPosts) { %>
            <a class="no-external" href="<%= post.url %>"><%= post.title %></a>
          <% } %>
        </footer>
      <% } %>
    </section>
  <% } %>
</div>
```
