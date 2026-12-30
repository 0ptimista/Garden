```{=html}
<div class="home-category-grid">
  <% for (const item of items) { %>
    <div class="home-category">
      <div class="home-category-kind"><%- item.label %></div>
      <section class="level3">
        <h3><a class="no-external" href="/tags/<%- item.id %>.html"><%- item.id %></a></h3>
        <p><%- item.summary %></p>
        <div class="home-category-entry">
          <% if (item.latest_url && item.latest_title) { %>
            最近一篇：<a class="no-external" href="<%- item.latest_url %>"><%- item.latest_title %></a>
          <% } %>
        </div>
      </section>
    </div>
  <% } %>
</div>
```
