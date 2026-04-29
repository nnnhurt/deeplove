from django.contrib import admin

from .models import FileRecord, Person


@admin.register(Person)
class PersonAdmin(admin.ModelAdmin):
    list_display = ("name", "email", "age", "created_at")


@admin.register(FileRecord)
class FileRecordAdmin(admin.ModelAdmin):
    list_display = (
        "filename",
        "user",
        "status",
        "file_size",
        "created_at",
    )
    list_filter = ("status",)
    search_fields = ("filename", "user__username")
    readonly_fields = ("id", "created_at", "updated_at")
