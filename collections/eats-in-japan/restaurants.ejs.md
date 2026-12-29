```{=html}
<%
  const attrSet = new Set(["cash only", "自助/放题", "连锁店"]);
  const humanCounts = new Map();
  const aiCounts = new Map();
  const allTagOrder = [];

  const registerTag = (tag) => {
    if (!humanCounts.has(tag)) {
      humanCounts.set(tag, 0);
      aiCounts.set(tag, 0);
      allTagOrder.push(tag);
    }
  };

  for (const item of items) {
    const tags = Array.isArray(item.tags) ? item.tags : [];
    const aiTags = Array.isArray(item.ai_tags) ? item.ai_tags : [];
    for (const tag of tags) {
      registerTag(tag);
      humanCounts.set(tag, humanCounts.get(tag) + 1);
    }
    for (const tag of aiTags) {
      registerTag(tag);
      aiCounts.set(tag, aiCounts.get(tag) + 1);
    }
  }

  const categoryTags = allTagOrder.filter((t) => !attrSet.has(t));
  const attributeTags = allTagOrder.filter((t) => attrSet.has(t));

  // Put richer cards (recommended -> note -> tweet -> human tags -> area -> rest) first
  const scoreItem = (item) => {
    const hasRec = item.recommended === true ? 16 : 0;
    const hasNote = item.note ? 8 : 0;
    const hasTweet = item.tweet_url ? 4 : 0;
    const hasHumanTags = Array.isArray(item.tags) && item.tags.length ? 2 : 0;
    const hasArea = item.area ? 1 : 0;
    return hasRec + hasNote + hasTweet + hasHumanTags + hasArea;
  };
  const sortedItems = [...items].sort((a, b) => scoreItem(b) - scoreItem(a));
  const recCount = sortedItems.filter((item) => item.recommended === true).length;
%>
<div class="eats-controls">
  <div class="eats-search-row">
    <input
      type="search"
      id="eats-search"
      class="eats-search-input"
      placeholder="搜店名、区域或备注……"
      aria-label="搜索餐厅"
    />
    <% if (recCount > 0) { %>
    <label class="eats-toggle" title="仅显示我特别推荐的店铺">
      <input type="checkbox" id="eats-only-recommended" />
      <span>★ 只看推荐（<%= recCount %>）</span>
    </label>
    <% } %>
    <label class="eats-toggle" title="开启后显示并参与筛选由 AI 根据店名补充的标签（卡片上以虚线标出）">
      <input type="checkbox" id="eats-include-ai" />
      <span>包含 AI 补充标签</span>
    </label>
    <span class="eats-ai-hint" id="eats-ai-hint" hidden>虚线 = AI 推测</span>
    <span class="eats-count" id="eats-count">共 <%= sortedItems.length %> 家</span>
    <button type="button" class="eats-reset-btn" id="eats-reset" hidden>重置</button>
  </div>

  <div class="eats-filter-group" role="group" aria-label="按品类筛选">
    <span class="eats-filter-label">品类</span>
    <div class="eats-filter-bar">
      <button type="button" class="eats-chip is-active" data-tag="__all__">
        全部 <span class="eats-chip-count"><%= sortedItems.length %></span>
      </button>
      <% for (const tag of categoryTags) { %>
        <button
          type="button"
          class="eats-chip"
          data-tag="<%= tag %>"
          data-human-count="<%= humanCounts.get(tag) %>"
          data-total-count="<%= humanCounts.get(tag) + aiCounts.get(tag) %>"
          <%= humanCounts.get(tag) === 0 ? 'data-ai-only="true"' : '' %>
        >
          <%= tag %> <span class="eats-chip-count"><%= humanCounts.get(tag) %></span>
        </button>
      <% } %>
    </div>
  </div>

  <% if (attributeTags.length) { %>
  <div class="eats-filter-group" role="group" aria-label="按属性筛选">
    <span class="eats-filter-label">属性</span>
    <div class="eats-filter-bar">
      <% for (const tag of attributeTags) { %>
        <button
          type="button"
          class="eats-chip"
          data-tag="<%= tag %>"
          data-human-count="<%= humanCounts.get(tag) %>"
          data-total-count="<%= humanCounts.get(tag) + aiCounts.get(tag) %>"
          <%= humanCounts.get(tag) === 0 ? 'data-ai-only="true"' : '' %>
        >
          <%= tag %> <span class="eats-chip-count"><%= humanCounts.get(tag) %></span>
        </button>
      <% } %>
    </div>
  </div>
  <% } %>
</div>

<div class="eats-grid" id="eats-grid">
  <% for (const item of sortedItems) { %>
    <% const tags = Array.isArray(item.tags) ? item.tags : []; %>
    <% const aiTags = Array.isArray(item.ai_tags) ? item.ai_tags : []; %>
    <% const hasHumanFooter = tags.length > 0 || Boolean(item.tweet_url); %>
    <% const hasAnyFooter = hasHumanFooter || aiTags.length > 0; %>
    <% const humanSearch = [item.name, item.area, item.note, tags.join(" ")].filter(Boolean).join(" ").toLowerCase(); %>
    <% const aiSearch = aiTags.join(" ").toLowerCase(); %>
    <article
      class="eats-card<%= item.recommended === true ? ' is-recommended' : '' %>"
      data-tags="<%= tags.join('|') %>"
      data-ai-tags="<%= aiTags.join('|') %>"
      data-recommended="<%= item.recommended === true ? 'true' : 'false' %>"
      data-search="<%= humanSearch %>"
      data-ai-search="<%= aiSearch %>"
    >
      <div class="eats-card-header">
        <div class="eats-card-title-row">
          <% if (item.map_url) { %>
            <a class="eats-card-title no-external" href="<%= item.map_url %>" target="_blank" rel="noopener noreferrer">
              <span><%= item.name %></span><span class="eats-ext-arrow" aria-hidden="true">↗</span>
            </a>
          <% } else { %>
            <span class="eats-card-title"><%= item.name %></span>
          <% } %>
          <% if (item.recommended === true) { %>
            <span class="eats-rec-badge" title="特别推荐">★ 推荐</span>
          <% } %>
        </div>
        <% if (item.area) { %>
          <span class="eats-card-area"><%= item.area %></span>
        <% } %>
      </div>
      <% if (item.note) { %>
        <p class="eats-card-note"><%= item.note %></p>
      <% } %>
      <% if (hasAnyFooter) { %>
      <div class="eats-card-footer<%= hasHumanFooter ? '' : ' eats-footer-ai-only' %>">
        <div class="eats-card-tags">
          <% for (const tag of tags) { %>
            <button type="button" class="eats-tag" data-tag="<%= tag %>" title="点击筛选「<%= tag %>」"><%= tag %></button>
          <% } %>
          <% for (const tag of aiTags) { %>
            <button type="button" class="eats-tag eats-tag-ai" data-tag="<%= tag %>" title="AI 根据店名推测的标签，点击筛选「<%= tag %>」"><%= tag %><span class="eats-ai-badge">AI</span></button>
          <% } %>
        </div>
        <% if (item.tweet_url) { %>
          <a class="eats-tweet-link" href="<%= item.tweet_url %>" target="_blank" rel="noopener noreferrer">推文记录</a>
        <% } %>
      </div>
      <% } %>
    </article>
  <% } %>
</div>

<p class="eats-empty" id="eats-empty" hidden>没有同时符合当前条件的餐厅，试试减少标签、开启「包含 AI 补充标签」或清空搜索词。</p>
```
