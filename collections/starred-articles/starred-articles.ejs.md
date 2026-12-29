```{=html}
<%
  const allPosts = [];
  for (const group of items) {
    const slug = group.slug || group.category;
    const posts = Array.isArray(group.posts) ? group.posts : [];
    for (const p of posts) {
      allPosts.push({
        ...p,
        _cat: group.category,
        _slug: slug,
      });
    }
  }
  const totalCount = allPosts.length;
  const timelinePosts = [...allPosts].sort((a, b) => {
    const da = String(a.added || "");
    const db = String(b.added || "");
    return db.localeCompare(da);
  });
%>
<div class="lib-root" id="lib-root">
  <div class="lib-controls">
    <div class="lib-top-row">
      <input
        type="search"
        id="lib-search"
        class="lib-search-input"
        placeholder="搜标题、来源、作者或笔记……"
        aria-label="搜索收藏的文章"
      />
      <div class="lib-view-switch" role="group" aria-label="视图切换">
        <button type="button" class="lib-view-btn is-active" data-view="grouped">按主题</button>
        <button type="button" class="lib-view-btn" data-view="timeline">时间流</button>
      </div>
      <span class="lib-count" id="lib-count">共 <%= totalCount %> 篇</span>
      <button type="button" class="lib-reset-btn" id="lib-reset" hidden>重置</button>
    </div>

    <div class="lib-filter-bar" role="group" aria-label="按主题筛选">
      <button type="button" class="lib-chip is-active" data-cat="__all__">
        全部 <span class="lib-chip-count"><%= totalCount %></span>
      </button>
      <% for (const group of items) { %>
        <% const slug = group.slug || group.category; %>
        <% const count = Array.isArray(group.posts) ? group.posts.length : 0; %>
        <button type="button" class="lib-chip" data-cat="<%= slug %>">
          <%= group.category %> <span class="lib-chip-count"><%= count %></span>
        </button>
      <% } %>
    </div>
  </div>

  <div class="lib-grouped" id="lib-grouped">
    <% for (const group of items) { %>
      <% const slug = group.slug || group.category; %>
      <% const posts = Array.isArray(group.posts) ? group.posts : []; %>
      <section class="lib-section" id="<%= slug %>" data-cat="<%= slug %>">
        <header class="lib-section-header">
          <h2 class="lib-section-title">
            <span><%= group.category %></span>
            <span class="lib-section-count" data-section-count><%= posts.length %></span>
          </h2>
          <% if (group.description) { %>
            <p class="lib-section-desc"><%= group.description %></p>
          <% } %>
        </header>

        <% if (posts.length) { %>
          <ol class="lib-list">
            <% for (const p of posts) { %>
              <% const related = Array.isArray(p.related) ? p.related : []; %>
              <% const searchBlob = [p.title, p.site, p.author, p.comment, group.category, related.join(" ")].filter(Boolean).join(" ").toLowerCase(); %>
              <li class="lib-item" data-cat="<%= slug %>" data-search="<%= searchBlob %>">
                <div class="lib-item-main">
                  <a class="lib-item-title no-external" href="<%= p.href %>" target="_blank" rel="noopener noreferrer">
                    <span><%= p.title %></span><span class="lib-ext-arrow" aria-hidden="true">↗</span>
                  </a>
                  <div class="lib-item-meta">
                    <% if (p.site) { %><span><%= p.site %></span><% } %>
                    <% if (p.author) { %><span><%= p.author %></span><% } %>
                    <% if (p.added) { %><span class="lib-item-date"><%= p.added %></span><% } %>
                    <% for (const rel of related) { %>
                      <a class="lib-rel-tag no-external" href="/tags/<%= rel %>.html">#<%= rel %></a>
                    <% } %>
                  </div>
                  <% if (p.comment) { %>
                    <p class="lib-item-comment"><%= p.comment %></p>
                  <% } %>
                </div>
              </li>
            <% } %>
          </ol>
        <% } else { %>
          <p class="lib-empty-note">这个主题先留空，之后读到合适的文章再补。</p>
        <% } %>
      </section>
    <% } %>
  </div>

  <div class="lib-timeline" id="lib-timeline" hidden>
    <ol class="lib-list lib-list-timeline">
      <% for (const p of timelinePosts) { %>
        <% const related = Array.isArray(p.related) ? p.related : []; %>
        <% const searchBlob = [p.title, p.site, p.author, p.comment, p._cat, related.join(" ")].filter(Boolean).join(" ").toLowerCase(); %>
        <li class="lib-item lib-item-timeline" data-cat="<%= p._slug %>" data-search="<%= searchBlob %>">
          <div class="lib-timeline-date"><%= p.added || "—" %></div>
          <div class="lib-item-main">
            <a class="lib-item-title no-external" href="<%= p.href %>" target="_blank" rel="noopener noreferrer">
              <span><%= p.title %></span><span class="lib-ext-arrow" aria-hidden="true">↗</span>
            </a>
            <div class="lib-item-meta">
              <button type="button" class="lib-cat-pill" data-cat="<%= p._slug %>"><%= p._cat %></button>
              <% if (p.site) { %><span><%= p.site %></span><% } %>
              <% if (p.author) { %><span><%= p.author %></span><% } %>
              <% for (const rel of related) { %>
                <a class="lib-rel-tag no-external" href="/tags/<%= rel %>.html">#<%= rel %></a>
              <% } %>
            </div>
            <% if (p.comment) { %>
              <p class="lib-item-comment"><%= p.comment %></p>
            <% } %>
          </div>
        </li>
      <% } %>
    </ol>
  </div>

  <p class="lib-empty" id="lib-empty" hidden>没有找到符合当前条件的文章，试试切换主题或清空搜索词。</p>
</div>
```
